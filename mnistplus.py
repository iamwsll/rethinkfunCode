from torch import nn
import torch
from torch.utils.data import DataLoader, Dataset

class MNISTDataset(Dataset):
    def __init__(self, file_path):
        self.images, self.labels = self._read_file(file_path)

    def _read_file(self, file_path):
        images = []
        labels = []
        with open(file_path, 'r') as f:
            next(f) # 跳过标题行
            for line in f:
                line = line.rstrip("\n")
                items = line.split(",")
                images.append([float(x) for x in items[1:]])
                labels.append(int(items[0]))
        return images, labels

    def __getitem__(self, index):
        image, label = self.images[index], self.labels[index]
        image = torch.tensor(image)
        image = image / 255.0 # 归一化
        image = (image - 0.1307) / 0.3081 # 标准化
        label = torch.tensor(label, dtype=torch.long)
        return image, label

    def __len__(self):
        return len(self.images)

class NeuralNetwork(nn.Module):
    def __init__(self):
        super(NeuralNetwork,self).__init__()
        self.model = nn.Sequential(
            nn.Linear(28*28,128,bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128,128,bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128,128,bias=False),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128,64,bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64,10,bias=False),
            nn.Softmax(dim=1)
        )

    def forward(self,x):
        x = self.model(x)
        return x
batch_size = 64
learning_rate = 0.1
num_epochs = 20
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

train_dataset = MNISTDataset("/home/wsll/workspace/deeplearning/rethinkfun/mnist/train/mnist_train.csv")
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_dataset = MNISTDataset("/home/wsll/workspace/deeplearning/rethinkfun/mnist/test/mnist_test.csv")
test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

model = NeuralNetwork().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(),lr=learning_rate)

model.train()
for epoch in range(num_epochs):
    total_loss = 0
    correct = 0
    total = 0
    for images,labels in train_loader:
        images,labels = images.to(device),labels.to(device)

        outputs = model(images)
        l2_norm = 0.0
        for param in model.parameters():
            l2_norm += param.pow(2).sum()
        loss = criterion(outputs,labels) + l2_norm * 1e-4

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
    
    avg_loss = total_loss / len(train_loader)
    train_acc = 100 * correct / total
    print(f"Epoch {epoch+1}/{num_epochs}, loss: {avg_loss:.4f}, accuracy: {train_acc:.2f}%")

model.eval()
correct = 0
total = 0
with torch.no_grad():
    for images,labels in test_loader:
        images,labels = images.to(device),labels.to(device)
        outputs = model(images)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)
print(f"Test Accuracy: {100 * correct / total:.2f}%")

        