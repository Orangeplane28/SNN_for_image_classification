import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt

from torchvision import datasets, transforms
from torch.utils.data import DataLoader

import snntorch as snn
from snntorch import spikegen
from snntorch import spikeplot as splt
from snntorch import utils


#===========================================================================================================
#Data parameters
#===========================================================================================================

# Training Parameters
batch_size=128 # batch = training samples
data_path='/tmp/data/mnist'
num_classes = 10  # MNIST has 10 output classes = (numbers 1-9)

# Torch Variable, the Neural Network import
dtype = torch.float
device = torch.device("cuda") if torch.cuda.is_available() else torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")


#===========================================================================================================
#Converting MNIST Data set into spikes
#===========================================================================================================

#https://snntorch.readthedocs.io/en/latest/tutorials/tutorial_1.html


# the transform method processes PIL images to pixels and tensors
transform = transforms.Compose([
            transforms.Resize((28,28)),
            transforms.Grayscale(),
            transforms.RandomRotation(10),      # rotation
            transforms.RandomAffine(0, translate=(0.1, 0.1)),  # translation
            transforms.ToTensor(),
            transforms.Normalize((0,), (1,))])


# Load MNIST dataset
mnist_train = datasets.MNIST(data_path, train=True, download=True, transform=transform)
mnist_test = datasets.MNIST(data_path, train=False, download=True, transform=transform)

# Create subset 1/10th of data
mnist_train_subset = snn.utils.data_subset(mnist_train, 10)
train_loader_subset = DataLoader(mnist_train_subset, batch_size=batch_size, shuffle=True)

#===========================================================================================================

#                                   SPIKE ENCODING
#changing static binary info into time varying spikes according to timesteps
#snntorch.spikege converts the data into spikes

#rate coding: good against noise, uses frequency of spikes, slower due to multiple time steps
#latency coding: measures intensity, efficient and good for temporal dataset
#delta modulation: measures differences in pixels, good for dynamic dataset

#FOR rate encoding, input intensity (MNIST pixel brightness) = frequency (rate) of spikes
#instead of pixel weight being 0.8, the pixel neuron spikes around 80% of the time around the time window

#Use bernouli trial -> two outcomes: success(p), failure(p-1) -> X∈{0(no spike),1(spike)}
#pixel with intensity 0.8 has 80% chance of spiking in time stamp, stochastic
#robustness against noise

#===========================================================================================================

#rate encoding visualization:
num_steps = 100 #100 timestamps
data = iter(train_loader_subset) #dataloader iterates through data
data_it, targets_it = next(data)
spike_data = spikegen.rate(data_it, num_steps=num_steps) #converts to spikes

print(spike_data.size())
torch.Size([100, 128, 1, 28, 28]) #100 timesteps, 128 batches, 1 channel (gray), 28x28

num_steps = 50
raw_vector = torch.ones(num_steps)*0.5
rate_coded_vector = torch.bernoulli(raw_vector)
print(f"Converted vector: {rate_coded_vector}")

data = iter(train_loader_subset)
data_it, targets_it = next(data)
spike_data = spikegen.rate(data_it, num_steps=num_steps)


#===========================================================================================================
#LIF Neurons
#===========================================================================================================

#beta decay is simplified
#spike -> membrane's soft reset

def leaky_integrate_and_fire(mem, x, w, beta, threshold=1):
  spk = (mem > threshold) # if membrane exceeds threshold, spk=1, else, 0
  mem = beta * mem + w*x - spk*threshold #membrane potential = decay + input(with weight) - reset
  return spk, mem

#biologically accurate decay rate
delta_t = torch.tensor(1e-3)
tau = torch.tensor(5e-3)
beta = torch.exp(-delta_t/tau)


#single neuron simulation:
#simulates spiking neuron with time varying input, showing how membrane potential evolves over LIF (leaky integrate and fire)
# Small step current input
w=0.21
cur_in = torch.cat((torch.zeros(10), torch.ones(190)*w), 0) #tensor starts with no stimuli -> after 10 constant stimuli
mem = torch.zeros(1)
spk = torch.zeros(1)
mem_rec = []
spk_rec = []

# neuron simulation
for step in range(num_steps):
  spk, mem = leaky_integrate_and_fire(cur_in[step], mem, w, beta) #built in LIF
  mem_rec.append(mem)
  spk_rec.append(spk)

# convert lists to tensors
mem_rec = torch.stack(mem_rec)
spk_rec = torch.stack(spk_rec)

print(f"Simulation complete: {spk_rec.sum().int().item()} spikes generated\n")


#--------------------------------

#built in lif:
lif1 = snn.Leaky(beta=0.8) #uses x (time varying), membrane potential [t-1] -> outputs new membrane potential and (chance of) spike
#calcualtes U (MEMBRANE POTENTIAL) -> U[t+1] = B*U[t] + weight*x[t] - B*spikeoutput*threshold

#===========================================================================================================
#Feedforward SNN
#===========================================================================================================
#pytorch connection between neurons, snntorch creates neurons

#Input (784) → FC + LIF → Hidden Layer(1000) → FC + LIF → Output (10)

#layer parameters:
#200 time steps and 784 neurons for input 200 x 742
num_inputs = 784 #input layer
num_hidden = 1000 #hidden layer
num_outputs = 10 #output layer (0 to 9)
beta = 0.99

# initialize layers
fc1 = nn.Linear(num_inputs, num_hidden) #input layer ->(LIF)-> hidden layer
lif1 = snn.Leaky(beta=beta)
fc2 = nn.Linear(num_hidden, num_outputs)
lif2 = snn.Leaky(beta=beta)

# Initialize membrane potential
mem1 = lif1.init_leaky() #init leaky -> mem1 = torch.zeros(batch_size, num_hidden)
mem2 = lif2.init_leaky()

#outputs
mem2_rec = []
spk1_rec = []
spk2_rec = []

#unsqueeze for one batch of data so [200,1,784]
spk_in = spikegen.rate_conv(torch.rand((200, 784))).unsqueeze(1) #uses rate encoding for spikes with one batch size (input)]

#forward pass
for step in range(num_steps):
    cur1 = fc1(spk_in[step]) # post-synaptic current = spk_in x weight -> signal arrival
    spk1, mem1 = lif1(cur1, mem1) # mem[t+1] = post-syn current + decayed membranem | if spike return that too
    cur2 = fc2(spk1) #weighted input is only fired neurons
    spk2, mem2 = lif2(cur2, mem2) #lif will give output of outputlayer

    mem2_rec.append(mem2)
    spk1_rec.append(spk1)
    spk2_rec.append(spk2)

# convert lists to tensors
mem2_rec = torch.stack(mem2_rec)
spk1_rec = torch.stack(spk1_rec)
spk2_rec = torch.stack(spk2_rec)

print(f"Network simulation complete:")
print(f"  Hidden layer spikes: {spk1_rec.sum().int().item()}")
print(f"  Output layer spikes: {spk2_rec.sum().int().item()}\n")

#===========================================================================================================
#Training SNN
#===========================================================================================================

#training configurations
# Temporal Dynamics
num_steps = 50
beta = 0.95
learning_rate = 5e-4
num_epochs = 30

# Full dataloaders for training
train_loader = DataLoader(mnist_train, batch_size=batch_size, shuffle=True, drop_last=True)
test_loader = DataLoader(mnist_test, batch_size=batch_size, shuffle=True, drop_last=True)

#------------------------------Define Network and forward function-----------------------------#

class Net(nn.Module):
    def __init__(self):
        super().__init__()

        # Initialize layers
        self.fc1 = nn.Linear(num_inputs, num_hidden)
        self.lif1 = snn.Leaky(beta=beta)
        self.fc2 = nn.Linear(num_hidden, num_outputs)
        self.lif2 = snn.Leaky(beta=beta)

    def forward(self, x):

        # Initialize hidden states at t=0
        mem1 = self.lif1.init_leaky()
        mem2 = self.lif2.init_leaky()

        # Record the final layer
        spk2_rec = []
        mem2_rec = []

        for step in range(num_steps):
            cur1 = self.fc1(x)
            spk1, mem1 = self.lif1(cur1, mem1)
            cur2 = self.fc2(spk1)
            spk2, mem2 = self.lif2(cur2, mem2)
            spk2_rec.append(spk2)
            mem2_rec.append(mem2)

        return torch.stack(spk2_rec, dim=0), torch.stack(mem2_rec, dim=0)

#---------------------------------Training SNN---------------------------------#
# Load the network onto CUDA if available
net = Net().to(device)

loss = nn.CrossEntropyLoss() #loss of output, how wrong predictions are
optimizer = torch.optim.Adam(net.parameters(), lr=5e-4, betas=(0.9, 0.999)) #optimize weights
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)

loss_hist = []
test_loss_hist = []
counter = 0

#-----------------------------Outer training loop----------------------
for epoch in range(num_epochs):
    net.train()
    iter_counter = 0
    epoch_train_loss = 0
    train_correct = 0
    train_total = 0
    
    for batch_idx, (data, targets) in enumerate(train_loader):
        data = data.to(device)
        targets = targets.to(device)
        
        # forward pass
        net.train()
        spk_rec, mem_rec = net(data.view(batch_size, -1))


        # initialize the loss & sum over time
        loss_val = torch.zeros((1), dtype=dtype, device=device)
        for step in range(num_steps):
            loss_val += loss(mem_rec[step], targets)

        # backward pass
        optimizer.zero_grad()
        loss_val.backward()
        optimizer.step()

        #metrics
        epoch_train_loss += loss_val.item()
        _, predicted = spk_rec.sum(dim=0).max(1)
        train_total += targets.size(0)
        train_correct += (predicted == targets).sum().item()
        
        #progress every 100 batches
        if batch_idx % 100 == 0:
            batch_acc = 100 * train_correct / train_total if train_total > 0 else 0
            print(f"  Batch {batch_idx:3d}/{len(train_loader)} | "
                  f"Loss: {loss_val.item():6.2f} | "
                  f"Acc: {batch_acc:5.2f}%")
    
    avg_train_loss = epoch_train_loss / len(train_loader)
    train_accuracy = 100 * train_correct / train_total
#-----------------------------Testing loop---------------------------------#
    net.eval()
    epoch_test_loss = 0
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for test_data, test_targets in test_loader:
            test_data = test_data.to(device)
            test_targets = test_targets.to(device)
            
            # forward pass
            test_spk, test_mem = net(test_data.view(batch_size, -1))
            
            # loss
            test_loss = torch.zeros((1), dtype=dtype, device=device)
            for step in range(num_steps):
                test_loss += loss(test_mem[step], test_targets)
            
            epoch_test_loss += test_loss.item()
            
            #Calculate accuracy
            _, predicted = test_spk.sum(dim=0).max(1)
            test_total += test_targets.size(0)
            test_correct += (predicted == test_targets).sum().item()
    
    avg_test_loss = epoch_test_loss / len(test_loader)
    test_accuracy = 100 * test_correct / test_total
    
    # ------------------------Learning Rate and Accuracy----------------------
    scheduler.step(avg_test_loss)
    
    print(f"\n{'='*70}")
    print(f"EPOCH {epoch+1:2d}/{num_epochs} COMPLETE")
    print(f"{'='*70}")
    print(f"Train Loss:     {avg_train_loss:6.2f}  |  Train Acc: {train_accuracy:6.2f}%")
    print(f"Test Loss:      {avg_test_loss:6.2f}  |  Test Acc:  {test_accuracy:6.2f}%")
    print(f"Learning Rate:  {optimizer.param_groups[0]['lr']:.6f}")
    print(f"{'='*70}\n")

print("\n Training Complete!\n")

