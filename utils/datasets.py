import torch
from torch.utils.data import Dataset

class LinearRegressionDataset(Dataset):
    def __init__(self, A, b, num_samples, device):
        """
        Generates (A, b) pairs on the fly.
        
        Args:
            m (int): Number of rows in A
            d (int): Number of columns in A
            num_samples (int): Number of (A, b) pairs to generate
            device (torch.device): Device (CPU/GPU)
        """
        self.A = A
        self.b = b
        self.m = A.shape[0]
        self.d = A.shape[1]
        self.num_samples = num_samples
        self.device = device

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        
        # Add a random perturbation to the A matrix
        # binary_mask = (abs(self.A) >= 1e-03).int()
        A = self.A + torch.randn(self.m, self.d, device=self.device)

        # Generate b vector randomly
        b = self.b + 0.2 * torch.randn(self.m, device=self.device)

        return A, b