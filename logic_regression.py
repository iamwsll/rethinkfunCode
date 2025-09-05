import torch

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
writer = SummaryWriter(log_dir='logs')

# 生成数据
input = torch.rand(100,3) #shape 为(100,3)的tensor,每个元素都是0-1
weight = torch.tensor([[1.1],[2.2],[3.3]])
bias = torch.tensor(4.4)
target = input @ weight + bias + 0.1*torch.randn(100,1)#target是100行1列的tensor,每个元素都是0-1,加入的噪声为正态分布

# 标准化/归一化
# mean = input.mean()
# std = input.std()
# input = (input - mean) / std