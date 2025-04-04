import collections
import os
import numpy as np
import logging

logging.basicConfig(format="[%(asctime)s] %(levelname)s: %(message)s", level=logging.INFO)

def load_data(args):
    logging.info("================== preparing data ===================")
    train_data, eval_data, test_data, microbe_init_entity_set, drug_init_entity_set, microbe_potential_entity_set, drug_origin_entity_set = load_association(args)
    n_entity, n_relation, kg = load_kg(args)
    logging.info("contructing microbes' kg triple sets ...")
    microbe_triple_sets = kg_propagation(args, kg, microbe_init_entity_set, args.microbe_triple_set_size, True)
    logging.info("contructing drugs' kg triple sets ...")
    drug_triple_sets = kg_propagation(args, kg, drug_init_entity_set, args.drug_triple_set_size, False)
    logging.info("constructing microbes' potential kg triple sets ... ")
    microbe_potential_triple_sets = kg_propagation(args, kg, microbe_potential_entity_set, args.microbe_potential_triple_set_size, False)
    logging.info("constructing drugs' origin kg triple sets ... ")
    drug_origin_triple_sets = kg_propagation(args, kg, drug_origin_entity_set, args.drug_origin_triple_set_size, False)

    return train_data, eval_data, test_data, n_entity, n_relation, microbe_triple_sets, drug_triple_sets, microbe_potential_triple_sets, drug_origin_triple_sets

def load_association(args):
    association_file = '../data/' + args.dataset + '/associations'
    logging.info("load association file: %s.npy", association_file)
    if os.path.exists(association_file + '.npy'):
        association_np = np.load(association_file + '.npy')
    else:
        association_np = np.loadtxt(association_file + '.txt', dtype=np.int32)
        np.save(association_file + '.npy', association_np)
    return dataset_split(association_np)

def sub_propagation(first_microbe, microbe_history_drug_dict, drug_history_microbe_dict,microbe_potential_drug_dict):
    for first_microbe in microbe_history_drug_dict.keys():
        for init_drug in microbe_history_drug_dict[first_microbe]:
            microbe_potential_drug = []
            for click_microbe in drug_history_microbe_dict[init_drug]:
                microbe_potential_drug = np.concatenate((microbe_potential_drug, microbe_history_drug_dict[click_microbe]))
            microbe_potential_drug_dict[first_microbe] = list(set(microbe_potential_drug))

def association_split(association_np):
    logging.info("splitting dataset to 6:2:2 ...")
    eval_ratio = 0.2
    test_ratio = 0.2
    n_associations = association_np.shape[0]

    eval_indices = np.random.choice(n_associations, size=int(n_associations * eval_ratio), replace=False)
    left = set(range(n_associations)) - set(eval_indices)
    test_indices = np.random.choice(list(left), size=int(n_associations * test_ratio), replace=False)
    train_indices = list(left - set(test_indices))

    microbe_init_entity_set, drug_init_entity_set, microbe_potential_entity_set, drug_origin_entity_set = collaboration_propagation(association_np, train_indices)

    train_indices = [i for i in train_indices if association_np[i][0] in microbe_init_entity_set.keys()]
    eval_indices = [i for i in eval_indices if association_np[i][0] in microbe_init_entity_set.keys()]
    test_indices = [i for i in test_indices if association_np[i][0] in microbe_init_entity_set.keys()]
    train_data = association_np[train_indices]
    eval_data = association_np[eval_indices]
    test_data = association_np[test_indices]

    return train_data, eval_data, test_data, microbe_init_entity_set, drug_init_entity_set, microbe_potential_entity_set, drug_origin_entity_set

def collaboration_propagation(association_np, train_indices):
    logging.info("contructing microbes' initial entity set ...")
    microbe_history_drug_dict = dict()
    drug_history_microbe_dict = dict()
    drug_neighbor_drug_dict = dict()
    microbe_potential_drug_dict = dict()
    drug_origin_drug_dict = dict()
    for i in train_indices:
        microbe = association_np[i][0]
        drug = association_np[i][1]
        association = association_np[i][2]
        if association == 1:
            if microbe not in microbe_history_drug_dict:
                microbe_history_drug_dict[microbe] = []
            microbe_history_drug_dict[microbe].append(drug)
            if drug not in drug_history_microbe_dict:
                drug_history_microbe_dict[drug] = []
            drug_history_microbe_dict[drug].append(microbe)

    logging.info("construct microbe's potential initial entity set ...")
    for first_microbe in microbe_history_drug_dict.keys():
        for init_drug in microbe_history_drug_dict[first_microbe]:
            microbe_potential_drug = []
            for click_microbe in drug_history_microbe_dict[init_drug]:
                microbe_potential_drug = np.concatenate((microbe_potential_drug, microbe_history_drug_dict[click_microbe]))
            microbe_potential_drug_dict[first_microbe] = list(set(microbe_potential_drug))

    logging.info("contructing drugs' initial entity set ...")
    for drug in drug_history_microbe_dict.keys():
        drug_nerghbor_drug = []
        for microbe in drug_history_microbe_dict[drug]:
            drug_nerghbor_drug = np.concatenate((drug_nerghbor_drug, microbe_history_drug_dict[microbe]))
        drug_neighbor_drug_dict[drug] = list(set(drug_nerghbor_drug))
    drug_list = set(association_np[:, 1])
    for drug in drug_list:
        if drug not in drug_neighbor_drug_dict:
            drug_neighbor_drug_dict[drug] = [drug]

    logging.info("contructing drugs' origin entity set ...")
    for drug in drug_list:
        drug_origin_drug_dict[drug] = [drug]

    return microbe_history_drug_dict, drug_neighbor_drug_dict, microbe_potential_drug_dict, drug_origin_drug_dict

def load_kg(args):
    kg_file = '../data/' + args.dataset + '/kg_final'
    logging.info("loading kg file: %s.npy", kg_file)
    if os.path.exists(kg_file + '.npy'):
        kg_np = np.load(kg_file + '.npy')
    else:
        kg_np = np.loadtxt(kg_file + '.txt', dtype=np.int32)
        np.save(kg_file + '.npy', kg_np)
    n_entity = len(set(kg_np[:, 0]) | set(kg_np[:, 2]))
    n_relation = len(set(kg_np[:, 1]))
    kg = construct_kg(kg_np)
    return n_entity, n_relation, kg

def construct_kg(kg_np):
    logging.info("constructing knowledge graph ...")
    kg = collections.defaultdict(list)
    for triple in kg_np:
        head = triple[0]
        relation = triple[1]
        tail = triple[2]
        if head not in kg:
            kg[head] = []
        kg[head].append((tail, relation))
        if tail not in kg:
            kg[tail] = []
        kg[tail].append((head, relation))

    return kg

def kg_propagation(args, kg, init_entity_set, set_size, is_microbe):
    triple_sets = collections.defaultdict(list)
    for obj in init_entity_set.keys():
        if is_microbe and args.n_layer == 0:
            n_layer = 1
        else:
            n_layer = args.n_layer
        for l in range(n_layer):
            h, r, t = [], [], []
            if l == 0:
                entities = init_entity_set[obj]
            else:
                entities = triple_sets[obj][-1][2]

            for entity in entities:
                for tail_and_relation in kg[entity]:
                    h.append(entity)
                    t.append(tail_and_relation[0])
                    r.append(tail_and_relation[1])

            if len(h) == 0:
                triple_sets[obj].append(triple_sets[obj][-1])
            else:
                indices = np.random.choice(len(h), size=set_size, replace=(len(h) < set_size))
                h = [h[i] for i in indices]
                r = [r[i] for i in indices]
                t = [t[i] for i in indices]
                triple_sets[obj].append((h, r, t))
    return triple_sets