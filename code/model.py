import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class KGCLMDA(nn.Module):
    def __init__(self, args, n_entity, n_relation):
        super(KGCLMDA, self).__init__()
        self._parse_args(args, n_entity, n_relation)
        self.entity_emb = nn.Embedding(self.n_entity, self.dim)
        self.relation_emb = nn.Embedding(self.n_relation, self.dim)
        self.attention = nn.Sequential(
                nn.Linear(self.dim*2, self.dim, bias=False),
                nn.Sigmoid(),
                nn.Linear(self.dim, 1, bias=False),
                nn.Sigmoid(),
                )
        # 多头注意力机制
        self.num_heads = args.num_heads
        self.ssl_temp = args.ssl_temp
        self.ssl_reg = args.ssl_reg
        self.ssl_reg_inter = args.ssl_reg_inter
        self._init_weight()

    def forward(
        self,
        drugs: torch.LongTensor,
        microbe_triple_set: list,
        drug_triple_set: list,
        microbe_potential_triple_set: list,
        drug_origin_triple_set: list,
    ):
        microbe_embeddings = []
        microbe_emb_0 = self.entity_emb(microbe_triple_set[0][0])
        microbe_intial_embedding = microbe_emb_0.mean(dim=1)
        microbe_embeddings.append(microbe_intial_embedding)
        for i in range(self.n_layer):
            h_emb = self.entity_emb(microbe_triple_set[0][i])
            r_emb = self.relation_emb(microbe_triple_set[1][i])
            t_emb = self.entity_emb(microbe_triple_set[2][i])
            microbe_emb_i = self._multihead_attention(h_emb, r_emb, t_emb)
            microbe_embeddings.append(microbe_emb_i)

        drug_embeddings = []
        drug_emb_origin = self.entity_emb(drugs)
        drug_emb_0 = self.entity_emb(drug_triple_set[0][0])
        drug_intial_embedding = drug_emb_origin
        drug_embeddings.append(drug_intial_embedding)
        for i in range(self.n_layer):
            h_emb = self.entity_emb(drug_triple_set[0][i])
            r_emb = self.relation_emb(drug_triple_set[1][i])
            t_emb = self.entity_emb(drug_triple_set[2][i])
            drug_emb_i = self._multihead_attention(h_emb, r_emb, t_emb)
            drug_embeddings.append(drug_emb_i)

        microbe_potential_embeddings = []
        microbe_potential_embeddings_0 = self.entity_emb(microbe_potential_triple_set[0][0])
        microbe_intial_potential_embedding = microbe_potential_embeddings_0.mean(dim=1)
        microbe_potential_embeddings.append(microbe_intial_potential_embedding)
        for i in range(self.n_layer):
            h_emb = self.entity_emb(microbe_potential_triple_set[0][i])
            r_emb = self.relation_emb(microbe_potential_triple_set[1][i])
            t_emb = self.entity_emb(microbe_potential_triple_set[2][i])
            microbe_potential_emb_i = self._multihead_attention(h_emb, r_emb, t_emb)
            microbe_potential_embeddings.append(microbe_potential_emb_i)

        drug_origin_embeddings = []
        drug_origin_embeddings_0 = self.entity_emb(drug_origin_triple_set[0][0])
        drug_intial_origin_embedding = drug_origin_embeddings_0.mean(dim=1)
        drug_origin_embeddings.append(drug_intial_origin_embedding)
        for i in range(self.n_layer):
            h_emb = self.entity_emb(drug_origin_triple_set[0][i])
            r_emb = self.relation_emb(drug_origin_triple_set[1][i])
            t_emb = self.entity_emb(drug_origin_triple_set[2][i])
            drug_origin_emb_i = self._multihead_attention(h_emb, r_emb, t_emb)
            drug_origin_embeddings.append(drug_origin_emb_i)

        if self.n_layer > 0 and (self.agg == 'sum' or self.agg == 'pool'):
            drug_emb_0 = self.entity_emb(drug_triple_set[0][0])
            drug_embeddings.append(drug_emb_0.mean(dim=1))
            
        scores = self.predict(microbe_embeddings, drug_embeddings, microbe_potential_embeddings, drug_origin_embeddings)
        return scores

    def predict(self, microbe_embeddings, drug_embeddings, microbe_potential_embeddings, drug_origin_embeddings):
        e_u = microbe_embeddings[0]
        e_v = drug_embeddings[0]
        e_p_u = microbe_potential_embeddings[0]
        e_o_v = drug_origin_embeddings[0]
        loss = 0
        if self.agg == 'concat':
            if len(microbe_embeddings) != len(drug_embeddings):
                raise Exception("Concat aggregator needs same length for microbe and drug embedding")
            loss += self.ssl_layer_loss(microbe_embeddings, microbe_potential_embeddings)
            loss += self.ssl_layer_loss(drug_embeddings, drug_origin_embeddings)

            for i in range(1, len(microbe_embeddings)):
                e_u = torch.cat((microbe_embeddings[i], e_u), dim=-1)
            for i in range(1, len(drug_embeddings)):
                e_v = torch.cat((drug_embeddings[i], e_v), dim=-1)
            for i in range(1, len(microbe_potential_embeddings)):
                e_p_u = torch.cat((microbe_potential_embeddings[i], e_p_u), dim=-1)
            for i in range(1, len(drug_origin_embeddings)):
                e_o_v = torch.cat((drug_origin_embeddings[i], e_o_v), dim=-1)

            e_u = torch.cat((e_u, e_p_u), dim=-1)
            e_v = torch.cat((e_o_v, e_v), dim=-1)
            
        scores = (e_v * e_u).sum(dim=1)
        scores = torch.sigmoid(scores)
        return scores, loss

    def _parse_args(self, args, n_entity, n_relation):
        self.n_entity = n_entity
        self.n_relation = n_relation
        self.dim = args.dim
        self.n_layer = args.n_layer
        self.agg = args.agg
        self.num_heads = args.num_heads

    def _init_weight(self):
        stdv = 1.0 / math.sqrt(self.dim)
        for weight in self.parameters():
            weight.data.uniform_(-stdv, stdv)

    def _multihead_attention(self, h_emb, r_emb, t_emb):
        batch_size = h_emb.shape[0]
        seq_len = h_emb.shape[1]
        dim = h_emb.shape[2]
        
        h_emb = h_emb.view(batch_size, -1, self.num_heads, dim // self.num_heads).transpose(1, 2)
        r_emb = r_emb.view(batch_size, -1, self.num_heads, dim // self.num_heads).transpose(1, 2)
        t_emb = t_emb.view(batch_size, -1, self.num_heads, dim // self.num_heads).transpose(1, 2)
        
        att_weights = torch.matmul(h_emb, r_emb.transpose(-1, -2)) / math.sqrt(dim // self.num_heads)
        att_weights = F.softmax(att_weights, dim=-1)
        emb_i = torch.matmul(att_weights, t_emb)
        emb_i = emb_i.transpose(1, 2).contiguous().view(batch_size, seq_len, dim)
        emb_i = emb_i.mean(dim=1)
        return emb_i

    def ssl_layer_loss(self, microbe_embedding, microbe_embedding_h):
        current_microbe_embeddings = microbe_embedding[0]
        previous_microbe_embeddings = microbe_embedding[1]
        if self.n_layer > 1:
            for i in range(2, self.n_layer):
                previous_microbe_embeddings = torch.cat((previous_microbe_embeddings, microbe_embedding[i]), dim=0)
        previous_microbe_embeddings_all = self.entity_emb.weight

        current_drug_embeddings = microbe_embedding_h[0]
        previous_drug_embeddings = microbe_embedding_h[1]
        if self.n_layer > 1:
            for i in range(2, self.n_layer):
                previous_drug_embeddings = torch.cat((previous_drug_embeddings, microbe_embedding_h[i]), dim=0)
        previous_drug_embeddings_all = self.entity_emb.weight

        norm_microbe_emb1 = F.normalize(current_microbe_embeddings)
        norm_microbe_emb2 = F.normalize(previous_microbe_embeddings)
        norm_all_microbe_emb = F.normalize(previous_microbe_embeddings_all)
        pos_score_microbe = torch.matmul(norm_microbe_emb1, norm_microbe_emb2.transpose(0, 1))
        ttl_score_microbe = torch.matmul(norm_microbe_emb1, norm_all_microbe_emb.transpose(0, 1))
        pos_score_microbe = torch.exp(pos_score_microbe / self.ssl_temp).sum(dim=1)
        ttl_score_microbe = torch.exp(ttl_score_microbe / self.ssl_temp).sum(dim=1)
        ssl_loss_microbe = -torch.log(pos_score_microbe / ttl_score_microbe).sum()

        norm_drug_emb1 = F.normalize(current_drug_embeddings)
        norm_drug_emb2 = F.normalize(previous_drug_embeddings)
        norm_all_drug_emb = F.normalize(previous_drug_embeddings_all)
        pos_score_drug = torch.matmul(norm_drug_emb1, norm_drug_emb2.transpose(0, 1))
        ttl_score_drug = torch.matmul(norm_drug_emb1, norm_all_drug_emb.transpose(0, 1))
        pos_score_drug = torch.exp(pos_score_drug / self.ssl_temp).sum(dim=1)
        ttl_score_drug = torch.exp(ttl_score_drug / self.ssl_temp).sum(dim=1)
        ssl_loss_drug = -torch.log(pos_score_drug / ttl_score_drug).sum()

        ssl_loss = self.ssl_reg * (ssl_loss_microbe + ssl_loss_drug)

        return ssl_loss