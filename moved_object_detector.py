import torch
import torch.nn.functional as F
from torch import nn
from transformers import DetrForObjectDetection
# Import the correct output class
from transformers.models.detr.modeling_detr import DetrObjectDetectionOutput

class DetrMovedObjectDetector(DetrForObjectDetection):
    def __init__(self, config):
        super().__init__(config)
        # We inherit self.model, self.class_labels_classifier, self.bbox_predictor

    def forward(self, pixel_values_curr, pixel_values_ref, pixel_mask_curr, pixel_mask_ref, labels=None):       
        """
        Forward pass for Moved Object Detection (Siamese Detr) with Full Manual Control.
        """
        
        # --- Helper to safely extract Tensor from Backbone Output ---
        def extract_last_feature(backbone_out):
            if hasattr(backbone_out, 'feature_maps'):
                feat = backbone_out.feature_maps[-1]
            elif isinstance(backbone_out, (tuple, list)):
                feat = backbone_out[0][-1]
            else:
                raise ValueError(f"Unknown backbone output format: {type(backbone_out)}")
            
            if isinstance(feat, (tuple, list)):
                feat = feat[0]
            return feat

        # --- 1. Siamese Backbone ---
        out_ref = self.model.backbone(pixel_values_ref, pixel_mask=pixel_mask_ref)
        features_ref = extract_last_feature(out_ref)
        out_curr = self.model.backbone(pixel_values_curr, pixel_mask=pixel_mask_curr)
        features_curr = extract_last_feature(out_curr)
        
        # --- 2. Feature Difference ---
        diff_features = features_curr - features_ref
        
        # --- 3. Input Projection ---
        src = self.model.input_projection(diff_features)
        
        # --- 4. Prepare Mask and Position Embeddings ---
        # Resize mask to match feature map shape (Batch, H_feat, W_feat)
        mask_curr = F.interpolate(
            pixel_mask_curr.unsqueeze(1).float(), 
            size=src.shape[-2:], 
            mode="nearest"
        ).squeeze(1).bool() 

        # Generate Position Embeddings
        pos_embed = self.model.backbone.position_embedding(pixel_values=src, pixel_mask=mask_curr)
        
        # Flatten everything for Transformer
        src_flatten = src.flatten(2).permute(0, 2, 1)             # (B, HW, 256)
        pos_embed_flatten = pos_embed.flatten(2).permute(0, 2, 1) # (B, HW, 256)
        mask_flatten = mask_curr.flatten(1)                       # (B, HW)

        # --- PREPARE 4D MASK ---
        # Create a 4D float mask (Batch, 1, 1, SeqLen)
        # 0.0 means keep, -1e9 means mask out.
        batch_size, seq_len = mask_flatten.shape
        expanded_mask = mask_flatten.unsqueeze(1).unsqueeze(1).float()
        expanded_mask = (1.0 - expanded_mask) * -1e9
        
        # Expand for broadcasting if necessary
        expanded_mask = expanded_mask.expand(batch_size, 1, seq_len, seq_len)

        # --- 5. Transformer Encoder (MANUAL BYPASS) ---
        
        # Bake position embeddings into content
        hidden_states = src_flatten + pos_embed_flatten
        
        for layer in self.model.encoder.layers:
            # Self-Attention
            residual = hidden_states
            attn_outputs = layer.self_attn(
                hidden_states=hidden_states, 
                attention_mask=expanded_mask,      
                spatial_position_embeddings=pos_embed_flatten,
                key_value_states=hidden_states,        
                output_attentions=False
            )
            hidden_states = attn_outputs[0]
            hidden_states = F.dropout(hidden_states, p=layer.dropout, training=self.training)
            hidden_states = layer.self_attn_layer_norm(hidden_states + residual)
            
            # Feed Forward
            residual = hidden_states
            hidden_states = layer.activation_fn(layer.fc1(hidden_states))
            hidden_states = F.dropout(hidden_states, p=layer.dropout, training=self.training)
            hidden_states = layer.fc2(hidden_states)
            hidden_states = F.dropout(hidden_states, p=layer.dropout, training=self.training)
            hidden_states = layer.final_layer_norm(hidden_states + residual)
            
        encoder_outputs = hidden_states

        # --- 6. Transformer Decoder (MANUAL BYPASS) ---
        
        query_embeds = self.model.query_position_embeddings.weight
        # (NumQueries, 256) -> (Batch, NumQueries, 256)
        query_embeds = query_embeds.unsqueeze(0).repeat(batch_size, 1, 1)
        num_queries = query_embeds.shape[1]
        
        # Cross-Attn Mask: (Batch, 1, NumQueries, SeqLen)
        decoder_cross_mask = (1.0 - mask_flatten.float()) * -1e9
        decoder_cross_mask = decoder_cross_mask.unsqueeze(1).unsqueeze(1)
        decoder_cross_mask = decoder_cross_mask.expand(batch_size, 1, num_queries, seq_len)

        # Initialize Decoder State with Object Queries
        hidden_states = query_embeds
        
        # Prepare Memory: Encoder Out + Pos Embeds
        memory = encoder_outputs + pos_embed_flatten
        
        for layer in self.model.decoder.layers:
            # A. Self-Attention (Queries attending to Queries)
            residual = hidden_states
            attn_outputs = layer.self_attn(
                hidden_states=hidden_states,
                attention_mask=None, 
                spatial_position_embeddings=query_embeds, # Use queries as pos
                key_value_states=hidden_states,
                output_attentions=False
            )
            hidden_states = attn_outputs[0]
            hidden_states = F.dropout(hidden_states, p=layer.dropout, training=self.training)
            hidden_states = layer.self_attn_layer_norm(hidden_states + residual)
            
            # B. Cross-Attention (Queries attending to Encoder Memory)
            residual = hidden_states
            attn_outputs = layer.encoder_attn(
                hidden_states=hidden_states,
                attention_mask=decoder_cross_mask,      # 4D Mask (B, 1, Q, K)
                spatial_position_embeddings=pos_embed_flatten, # Key Pos
                key_value_states=memory,       # Values (memory w/ pos baked in)
                output_attentions=False
            )
            hidden_states = attn_outputs[0]
            hidden_states = F.dropout(hidden_states, p=layer.dropout, training=self.training)
            hidden_states = layer.encoder_attn_layer_norm(hidden_states + residual)
            
            # C. Feed Forward
            residual = hidden_states
            hidden_states = layer.activation_fn(layer.fc1(hidden_states))
            hidden_states = F.dropout(hidden_states, p=layer.dropout, training=self.training)
            hidden_states = layer.fc2(hidden_states)
            hidden_states = F.dropout(hidden_states, p=layer.dropout, training=self.training)
            hidden_states = layer.final_layer_norm(hidden_states + residual)

        sequence_output = hidden_states

        # --- 7. Prediction Heads ---
        logits = self.class_labels_classifier(sequence_output)
        pred_boxes = self.bbox_predictor(sequence_output).sigmoid()

        # --- 8. Output ---
        return DetrObjectDetectionOutput(
            loss=None, 
            logits=logits,
            pred_boxes=pred_boxes,
            last_hidden_state=sequence_output,
            encoder_last_hidden_state=encoder_outputs
        )