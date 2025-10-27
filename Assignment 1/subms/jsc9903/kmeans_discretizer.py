import tqdm
import torch

class KMeansDiscretizer:
	"""
	Simplified and modified version of KMeans algorithm from sklearn.

	Code borrowed from https://github.com/notmahi/miniBET/blob/main/behavior_transformer/bet.py
	"""

	def __init__(
		self,
		num_bins: int = 100,
		kmeans_iters: int = 50,
	):
		super().__init__()
		self.n_bins = num_bins
		self.kmeans_iters = kmeans_iters

	def fit(self, input_actions: torch.Tensor) -> None:
		self.bin_centers = KMeansDiscretizer._kmeans(
			input_actions, nbin=self.n_bins, niter=self.kmeans_iters
		)

	@classmethod
	def _kmeans(cls, x: torch.Tensor, nbin: int = 512, niter: int = 50):
		"""
		Function implementing the KMeans algorithm.

		Args:
			x: torch.Tensor: Input data - Shape: (N, D)
			nbin: int: Number of bins
			niter: int: Number of iterations
		"""

		# TODO: Implement KMeans algorithm to cluster x into nbin bins. Return the bin centers - shape (nbin, x.shape[-1])
		# bin_centers = None
		N, D = x.shape
		indices = torch.randperm(N)[:nbin]
		centers = x[indices].clone()
		for i in range(niter):
			distances = torch.cdist(x, centers)
			labels = distances.argmin(dim=1)
			new_centers = []
			for j in range(nbin):
				mask = (labels == j)
				if mask.sum() > 0:
					new_center = x[mask].mean(dim=0)
				else:
					new_center = centers[j]
				new_centers.append(new_center)
			centers = torch.stack(new_centers, dim=0)
		bin_centers = centers
		return bin_centers