##Logistic Regression working with images##
#
#windows
#pip install numpy matplotlib torch==1.7.0+cpu torchvision==0.8.1+cpu torchaudio==0.7.0 -f https://download.pytorch.org/whl/torch_stable.html
import torch
import torchvision
from torchvision.datasets import MNIST
import matplotlib.pyplot as plt
from torchvision import transforms
#importing dataset MNIST from torchvision library



#download the dataset
dataset=MNIST(root='data/',download=True)

#root='data/'

#This is where PyTorch will store the dataset locally.

#If the folder doesn’t exist, PyTorch creates it.

#download=True

#PyTorch automatically downloads MNIST from the official URL.

#No need to manually download or save CSV.

#dataset object

#This is not a pandas DataFrame.

#It’s a PyTorch Dataset object, which allows:

#Easy integration with DataLoader

#Batch processing

#Automatic shuffling

#Transformations (e.g., converting images to tensors, normalizing)
#this is used beacause we are working with large datasets and also we can do all the thing automatically 
print(len(dataset))
#so there are 60000 images used for training our model and also there is a test dataset but there is validation dataset and we have to prepare that
#also we can prepare test_dataset by train=false
test_dataset=MNIST(root='data/',train=False)
print(len(test_dataset))#so there are 10000 images in test_dataset

#lets see some sample images
print(dataset[0])#output is (<PIL.Image.Image image mode=L size=28x28 at 0x1B4C4555AC0>, 5)->PIL is from Pillow library 28*28 pixels
#we can view the image using matplotlib 
image,label=dataset[0]
# Get first image and label
image, label = dataset[0]

# Plot the image
plt.imshow(image, cmap='gray')  # squeeze() removes extra channel dim
#plt.title(f"Label: {label}")
#plt.axis('off')  # optional, hides axes
#plt.show()
# image,label=dataset[6000]
#plt.imshow(image,cmap='gray')
#plt.show()
#pytorch does not know how to work with images so we have to convert these images to tensors
#now converting all the images to tensors
dataset=MNIST(root='data/',train=True,transform=transforms.ToTensor())#converting all the images to tensors
img_tensor,label = dataset[0]
# print(img_tensor.shape,label)
#the image is converted to 1*28*28 tensor , the first demension tracks colour channels
#lets look some sample

print(img_tensor[:,10:15,10:15])
print(torch.max(img_tensor),torch.min(img_tensor))#[1,5,5]
#⬛ ⬛ ░ ▒ ⬛
#⬛ ▒ ▓ ░ ⬛
#⬛ ▔ █ ░ ⬛
#⬛ ░ ▓ ▒ ⬛
#⬛ ⬛ ░ ⬛ ⬛
## Plot the image by passing in the 28x28 matrix
#plt.imshow(img_tensor[0,10:15,10:15], cmap='gray');
#since there is no validation set so we must manually split 60000 into training and validation set by using random_split
from torch.utils.data import random_split
train_ds,val_ds = random_split(dataset,[50000,10000])
print(len(train_ds),len(val_ds))
#it is essential to choose the random smple for creating a validation set, trainng 
#data is often sorted by the target label images of 0's , 1's.......and in contrast training set would not contain 8's and 9's


#now we are creating data loaders to help us load the data in batches. we will use the batch size of 128

#  Traditional ML (scikit-learn / pandas)
# Data usually fits in memory.
# Example: raw_df might have thousands of rows × tens of columns.

# You can train on the entire dataset at once:

# model.fit(X_train, y_train)
# ✅ No need for batches
# ✅ No need for data loaders

# 2️⃣ Deep Learning in PyTorch
# Data can be very large:

# Images (e.g., MNIST: 28×28 × 60,000 images)

# Audio

# Video

# Neural networks have millions of parameters

# Feeding all data at once would:

# Use too much GPU memory

# Slow down training

# Solution → Split data into batches
# batch_size=128 → feed 128 images at a time to the network

# shuffle=True → randomizes order each epoch (helps training)

# Returns tensors, ready for PyTorch models:



from torch.utils.data import DataLoader
batch_size = 128
train_loader = DataLoader(train_ds,batch_size,shuffle=True)
val_loader = DataLoader(val_ds,batch_size)
#we set shuffle=True for the training data loader to ensure that the batches generated in each epochs are different.
#this randomization helps generalize and speed up the training process
#since validation data loader is used only for evaluating the model so there is no need for shuffling the images

#MODEL
#a logistic regression model is almost identical to linear model it contains weights and bias matrices and the output is obtained using simple matrix (pred=x@w.t()+b)
# As we did with linear regression, we can use nn.Linear to create the model instead of manually creating and initializing the matrices.

# Since nn.Linear expects each training example to be a vector, each 1x28x28 image tensor is flattened into a vector of size 784 (28*28) before being passed into the model.

# The output for each image is a vector of size 10, with each element signifying the probability of a particular target label (i.e., 0 to 9). The predicted label for an image is simply the one with the highest probability.
import torch.nn as nn
input_size = 28*28
num_classes = 10#number of output classes
#Logistic regression model
model=nn.Linear(input_size,num_classes)

print(model.weight.shape)
model.weight
#torch.nn is for neural network layers and loss function
print(model.bias)
#lets try and generate some output we will take the input of 100 images from our dataset and pass them into our model
for images,label in train_loader:
    print(label)
    print(images.shape)
    outputs = model(images)#to check what image machine thinks it is
    break

#the above code is showing err because tensor is [1,28,28]
#it is not flattened properly
#we need to flattened properly we will use .reshape method of a tensor which will allow us to efficiently view each image as a flat vector
class MinistModel(nn.Module):
    def __init__(self):
        super(). __init__()
        self.linear = nn.Linear(input_size,num_classes)

    def forward(self,xb):
        xb = xb.reshape(-1,784)
        out = self.linear(xb)
        return out
model = MinstModel()

#Inside the `__init__` constructor method, we instantiate the weights and biases using `nn.Linear`. And inside the `forward` method, which is invoked when we pass a batch of inputs to the model, we flatten the input tensor and pass it into `self.linear`.

#`xb.reshape(-1, 28*28)` indicates to PyTorch that we want a *view* of the `xb` tensor with two dimensions. The length along the 2nd dimension is 28\*28 (i.e., 784). One argument to `.reshape` can be set to `-1` (in this case, the first dimension) to let PyTorch figure it out automatically based on the shape of the original tensor.

#Note that the model no longer has `.weight` and `.bias` attributes (as they are now inside the `.linear` attribute), but it does have a `.parameters` method that returns a list containing the weights and bias.
print(model.linear.weight.shape,model.linear.bias.shape)
print(model.parameters())##containing the list of all weight and biases

for images,labels in train_loader:
    outputs = model(images)

print(outputs.shape)
print(outputs[:2].data)

#IMPORTANT 
#why are there negative numbers these are scores not probability
#so we have to convert them into probability positve=model is confident but is negative the model is less confidident
#using softmax
#to choose the final digit _, predicted = torch.max(outputs, 1)
#to convert the output rows into probabilities we use the softmax function
import torch.nn.functional as F
#The softmax function is included in the `torch.nn.functional` package and requires us to specify a dimension along which the function should be applied.

#apply softmax for each output row 
probs=F.softmax(outputs,dim=1)
#look at sample probabilities
print("Sample probabilities:\n", probs[:2].data)
# Add up the probabilities of an output row
print("Sum: ", torch.sum(probs[0]).item())

#Finally, we can determine the predicted label for each image by simply choosing the index of the element with the highest probability in each output row. We can do this using torch.max, which returns each row's largest element and the corresponding index.

max_probs,preds = torch.max(probs,dim=1)
print(preds)
print(max_probs)
#We need to train the model, i.e., adjust the weights using gradient descent to make better predictions.

def accuracy(outputs, labels):
    _, preds = torch.max(outputs, dim=1)
    return torch.tensor(torch.sum(preds == labels).item() / len(preds))
#The `==` operator performs an element-wise comparison of two tensors with the same shape and returns a tensor of the same shape, containing `True` for unequal elements and `False` for equal elements. Passing the result to `torch.sum` returns the number of labels that were predicted correctly. Finally, we divide by the total number of images to get the accuracy. 

# Note that we don't need to apply softmax to the outputs since its results have the same relative order. This is because `e^x` is an increasing function, i.e., if `y1 > y2`, then `e^y1 > e^y2`. The same holds after averaging out the values to get the softmax.

# Let's calculate the accuracy of the current model on the first batch of data.
accuracy(outputs, labels) 
#if dim=1,left to right
#if dim=0, right to left
#the == operator performs an element wise comparision of two tensors with the same shape and return the tensors of the same shape
#containing true if unequal and false if equal

loss_fn = F.cross_entropy
#calculate the loss for the current batch of data
loss=loss_fn(outputs,labels)
print(loss)

#training the model
#now that we have defined the data loaders,loss  functions and optimizers we are ready to train the model. 
#the training process is similar to linear regression with the addition of validation phase to evaluate the model in each epoch.

#for epoch in range(num_epochs):
    # Training phase
    #for batch in train_loader:
        # Generate predictions
        # Calculate loss
        # Compute gradients
        # Update weights
        # Reset gradients
    
    # Validation phase
    #for batch in val_loader:
        # Generate predictions
        # Calculate loss
        # Calculate metrics (accuracy etc.)
    # Calculate average validation loss & metrics
    
    # Log epoch, loss & metrics for inspection
def fit(epochs,lr,model,train_loader,val_loader,opt_func=torch.optim.SGD):
    optimizer=opt_func(model.parameters(),lr)
    history=[]
    for epoch in range(epochs):
        #training process
        for batch in train_loader:
            loss=model.training_step(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        #validation step
        result=evaluate(model,val_loader)
        model.epoch_end(epoch,result)
        history.append(result)

    return history


def evaluate(model,val_loader):
    outputs = [model.validation_step(batch) for batch in val_loader]
    return model.validation_epoch_end(outputs)
class MnistModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(input_size,num_classes)

    def forward(self,xb):
        xb = xb.reshape(-1,784)
        out = self.Linear(xb)
        return out
    
     def forward(self, xb):
        xb = xb.reshape(-1, 784)
        out = self.linear(xb)
        return out
    
    def training_step(self, batch):
        images, labels = batch 
        out = self(images)                  # Generate predictions
        loss = F.cross_entropy(out, labels) # Calculate loss
        return loss
    
    def validation_step(self, batch):
        images, labels = batch 
        out = self(images)                    # Generate predictions
        loss = F.cross_entropy(out, labels)   # Calculate loss
        acc = accuracy(out, labels)           # Calculate accuracy
        return {'val_loss': loss, 'val_acc': acc}
        
    def validation_epoch_end(self, outputs):
        batch_losses = [x['val_loss'] for x in outputs]
        epoch_loss = torch.stack(batch_losses).mean()   # Combine losses
        batch_accs = [x['val_acc'] for x in outputs]
        epoch_acc = torch.stack(batch_accs).mean()      # Combine accuracies
        return {'val_loss': epoch_loss.item(), 'val_acc': epoch_acc.item()}
    
    def epoch_end(self, epoch, result):
        print("Epoch [{}], val_loss: {:.4f}, val_acc: {:.4f}".format(epoch, result['val_loss'], result['val_acc']))
    
model = MnistModel()