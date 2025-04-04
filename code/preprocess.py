import argparse
import numpy as np
import logging
import torch
import torch.nn as nn
import torch.optim as optim

logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)

association_FILE_NAME = {'data': 'microbe_drug.dat'}
SEP = {'data': '\t'}
THRESHOLD = {'data': 0}

class TransE(nn.Module):
    def __init__(self, n_entity, n_relation, dim, margin=1.0):
        super(TransE, self).__init__()
        self.entity_emb = nn.Embedding(n_entity, dim)
        self.relation_emb = nn.Embedding(n_relation, dim)
        self.margin = margin
        self.init_weights()

    def init_weights(self):
        nn.init.xavier_uniform_(self.entity_emb.weight)
        nn.init.xavier_uniform_(self.relation_emb.weight)

    def forward(self, head, relation, tail):
        head_emb = self.entity_emb(head)
        relation_emb = self.relation_emb(relation)
        tail_emb = self.entity_emb(tail)
        return head_emb + relation_emb - tail_emb

    def loss(self, pos_scores, neg_scores):
        return torch.mean(torch.relu(self.margin + pos_scores - neg_scores))

def read_drug_index_to_entity_id_file(dataset):
    file = f'/media/sda1/liumeiling/ssj/KGCLMDA---aBiofilm/data/{dataset}/drug-entity_id.txt'
    logging.info("reading drug index to entity id file: %s", file)
    drug_index_old2new = dict()
    entity_id2index = dict()
    i = 0
    for line in open(file, encoding='utf-8').readlines():
        drug_index = line.strip().split('\t')[0]
        satori_id = line.strip().split('\t')[1]
        drug_index_old2new[drug_index] = i
        entity_id2index[satori_id] = i
        i += 1
    return drug_index_old2new, entity_id2index

def convert_association(dataset, drug_index_old2new, entity_id2index):
    file = f'/media/sda1/liumeiling/ssj/KGCLMDA---aBiofilm/data/{dataset}/{association_FILE_NAME[dataset]}'
    logging.info("reading association file: %s", file)
    
    drug_set = set(drug_index_old2new.values())
    microbe_pos_associations = dict()
    microbe_neg_associations = dict()
    
    for line in open(file, encoding='utf-8').readlines()[1:]:
        array = line.strip().split(SEP[dataset])
        drug_index_old = array[1]
        
        if drug_index_old not in drug_index_old2new.keys():  
            continue
        drug_index = drug_index_old2new[drug_index_old]
        
        microbe_index_old = array[0]
        association = float(array[2])
        if association >= THRESHOLD[dataset]:
            if microbe_index_old not in microbe_pos_associations:
                microbe_pos_associations[microbe_index_old] = set()
            microbe_pos_associations[microbe_index_old].add(drug_index)
        else:
            if microbe_index_old not in microbe_neg_associations:
                microbe_neg_associations[microbe_index_old] = set()
            microbe_neg_associations[microbe_index_old].add(drug_index)

    write_file = f'/media/sda1/liumeiling/ssj/KGCLMDA---aBiofilm/data/{dataset}/associations.txt'
    logging.info("converting association file to: %s", write_file)
    writer = open(write_file, 'w', encoding='utf-8')
    writer_idx = 0
    microbe_cnt = 0
    microbe_index_old2new = dict()
    for microbe_index_old, pos_drug_set in microbe_pos_associations.drugs():
        if microbe_index_old not in microbe_index_old2new:
            microbe_index_old2new[microbe_index_old] = microbe_cnt
            microbe_cnt += 1
        microbe_index = microbe_index_old2new[microbe_index_old]
        for drug in pos_drug_set:
            writer_idx += 1
            writer.write('%d\t%d\t1\n' % (microbe_index, drug))
        unwatched_set = drug_set - pos_drug_set
        if microbe_index_old in microbe_neg_associations:
            unwatched_set -= microbe_neg_associations[microbe_index_old]
        for drug in np.random.choice(list(unwatched_set), size=len(pos_drug_set), replace=False):
            writer_idx += 1
            writer.write('%d\t%d\t0\n' % (microbe_index, drug))
    writer.close()
    
    logging.info("number of microbes: %d", microbe_cnt)
    logging.info("number of drugs: %d", len(drug_set))
    logging.info("number of interactions: %d", writer_idx)

def convert_kg(dataset, entity_id2index):
    file = f'/media/sda1/liumeiling/ssj/KGCLMDA---aBiofilm/data/{dataset}/kg.txt'
    logging.info("reading kg file: %s", file)
    write_file = f'/media/sda1/liumeiling/ssj/KGCLMDA---aBiofilm/data/{dataset}/kg_final.txt'
    logging.info("converting kg file to: %s", write_file)
    
    entity_cnt = len(entity_id2index)
    relation_id2index = dict()
    relation_cnt = 0
    
    writer = open(write_file, 'w', encoding='utf-8')
    writer_idx = 0
    for line in open(file, encoding='utf-8').readlines():
        array = line.strip().split('\t')
        head_old = array[0]
        relation_old = array[1]
        tail_old = array[2]

        if head_old not in entity_id2index:
            entity_id2index[head_old] = entity_cnt
            entity_cnt += 1
        head = entity_id2index[head_old]

        if tail_old not in entity_id2index:
            entity_id2index[tail_old] = entity_cnt
            entity_cnt += 1
        tail = entity_id2index[tail_old]

        if relation_old not in relation_id2index:
            relation_id2index[relation_old] = relation_cnt
            relation_cnt += 1
        relation = relation_id2index[relation_old]

        writer.write('%d\t%d\t%d\n' % (head, relation, tail))
        writer_idx += 1
    writer.close()
    
    logging.info("number of entities (containing drugs): %d", entity_cnt)
    logging.info("number of relations: %d", relation_cnt)
    logging.info("number of triples: %d", writer_idx)
    
    # 使用TransE对知识图谱进行预训练
    kg_np = np.loadtxt(write_file, dtype=np.int32)
    heads = torch.LongTensor(kg_np[:, 0])
    relations = torch.LongTensor(kg_np[:, 1])
    tails = torch.LongTensor(kg_np[:, 2])
    
    model = TransE(entity_cnt, relation_cnt, 64)
    optimizer = optim.Adam(model.parameters(), lr=0.01)
    
    for epoch in range(100):
        optimizer.zero_grad()
        pos_scores = torch.norm(model(heads, relations, tails), p=2, dim=1)
        neg_heads = torch.randint(0, entity_cnt, (heads.shape[0],))
        neg_scores = torch.norm(model(neg_heads, relations, tails), p=2, dim=1)
        loss = model.loss(pos_scores, neg_scores)
        loss.backward()
        optimizer.step()
        logging.info(f"Epoch {epoch+1}, Loss: {loss.drug()}")
    
    
    entity_embeddings = model.entity_emb.weight.detach().numpy()
    relation_embeddings = model.relation_emb.weight.detach().numpy()
    
    return entity_id2index, relation_id2index

if __name__ == '__main__':
    np.random.seed(555)

    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', type=str, default='data', help='which dataset to preprocess')
    args = parser.parse_args()

    drug_index_old2new, entity_id2index = read_drug_index_to_entity_id_file(args.dataset)
    convert_association(args.dataset, drug_index_old2new, entity_id2index)
    entity_id2index, relation_id2index = convert_kg(args.dataset, entity_id2index)

    logging.info("data %s preprocess: done.", args.dataset)