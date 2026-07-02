#feedforward neural network and training on gpu
import torch
import numpy as np
import torchvision
from torchvision.datasets import MNIST
from torchvision.transforms import ToTensor
from torch.utils.data.sampler import SubsetRandomSampler
from torch.utils.data.dataloader import DataLoader
dataset=MNIST(root='data/',download=True,transform=ToTensor)

def split_indices(n,val_pct):
    #determine size of validation set
    n_val = int(val_pct*n)
    #create random permutation of 0 to n-1
    idxs = np.random.permutation(n)
    #pick first n_val indices for validation set
    return idxs[n_val:],idxs[:n_val]
#the above function seperates training set and validation set
#val_pct=fraction
#for example suppose val_pct=0.2 and total number of samples are 10
#n_val = 0.2*10=2

batch_size=100
train_indices, val_indices = split_indices(len(dataset), val_pct=0.2)
#training sampler and data loader

train_sampler = SubsetRandomSampler(train_indices)
train_dl = DataLoader(dataset,batch_size,sampler=train_sampler)
#validation sampler and dataloader
valid_sampler = SubsetRandomSampler(val_indices)
valid_dl=DataLoader(dataset,batch_size,sampler=valid_sampler)

#using a gpu
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
# print(device)
def to_device(data,device):
    #move tensor to choden device
    
