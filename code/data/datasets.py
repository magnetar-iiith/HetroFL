import torchvision
import torchvision.transforms as transforms
from .partition import dirichlet_partition

def get_cifar_datasets(dataset_name="CIFAR10", num_clients=10, alpha=0.5):
    transform_train = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    transform_test = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)),
    ])

    if dataset_name == "CIFAR10":
        train_ds = torchvision.datasets.CIFAR10(root='./data_cache', train=True, download=True, transform=transform_train)
        test_ds = torchvision.datasets.CIFAR10(root='./data_cache', train=False, download=True, transform=transform_test)
        num_classes = 10
    else:
        train_ds = torchvision.datasets.CIFAR100(root='./data_cache', train=True, download=True, transform=transform_train)
        test_ds = torchvision.datasets.CIFAR100(root='./data_cache', train=False, download=True, transform=transform_test)
        num_classes = 100

    client_datasets = dirichlet_partition(train_ds, num_clients, alpha)
    return train_ds, test_ds, client_datasets, num_classes
