import argparse
import torch
import numpy as np
from data_loader import load_data
from train import train
import os

parser = argparse.ArgumentParser()
parser.add_argument('-d', '--dataset', type=str, default='music', help='which dataset to use (music, book, movie)')
parser.add_argument('--n_epoch', type=int, default=100, help='the number of epochs')
parser.add_argument('--batch_size', type=int, default=2048, help='batch size')
parser.add_argument('--n_layer', type=int, default=3, help='depth of layer')
parser.add_argument('--lr', type=float, default=0.1, help='learning rate')
parser.add_argument('--l2_weight', type=float, default=1e-4, help='weight of the l2 regularization term')

parser.add_argument('--dim', type=int, default=64, help='dimension of entity and relation embeddings')
parser.add_argument('--microbe_triple_set_size', type=int, default=40, help='the number of triples in triple set of microbe')
parser.add_argument('--microbe_potential_triple_set_size', type=int, default=128, help='the number of triples in triple set of microbe potential set')
parser.add_argument('--drug_origin_triple_set_size', type=int, default=40, help='the number of triples in triple set of drug origin')
parser.add_argument('--drug_triple_set_size', type=int, default=128, help='the number of triples in triple set of drug')

parser.add_argument('--agg', type=str, default='concat', help='the type of aggregator (sum, pool, concat, avg)')
parser.add_argument('--num_heads', type=int, default=4, help='number of heads for multi-head attention')

parser.add_argument('--use_cuda', type=bool, default=False, help='whether using gpu or cpu')
parser.add_argument('--random_flag', type=bool, default=False, help='whether using random seed or not')

parser.add_argument('--ssl_temp', type=float, default=0.1, help='SSL temperature parameter')
parser.add_argument('--ssl_reg', type=float, default=1e-07, help='SSL regularization parameter')
parser.add_argument('--ssl_reg_inter', type=float, default=1e-06, help='SSL inter-regularization parameter')

args = parser.parse_args()
args.use_cuda = False

def set_random_seed(np_seed, torch_seed):
    np.random.seed(np_seed)                  
    torch.manual_seed(torch_seed)  
    if args.use_cuda and torch.cuda.is_available(): 
        torch.cuda.manual_seed(torch_seed)      
        torch.cuda.manual_seed_all(torch_seed)     

if not args.random_flag:
    set_random_seed(304, 2018)

data_info = load_data(args)

ssl_temp = 0.1
ssl_reg = 1e-07
ssl_reg_inter = 1e-06
base_save_path = "/media/sda1/liumeiling/ssj/KGCLMDA---MDAD/结果"

args.ssl_temp = ssl_temp
args.ssl_reg = ssl_reg
args.ssl_reg_inter = ssl_reg_inter

print(f"\nStarting Experiment with ssl_temp={ssl_temp}, ssl_reg={ssl_reg}, ssl_reg_inter={ssl_reg_inter}\n")

args.save_path = os.path.join(base_save_path, f"ssl_temp_{ssl_temp}_ssl_reg_{ssl_reg}_ssl_reg_inter_{ssl_reg_inter}")
os.makedirs(args.save_path, exist_ok=True)

train(args, data_info)