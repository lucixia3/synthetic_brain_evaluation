"""
Module for computing various similarity metrics between two sets of samples originating from multivariate distributions.

This module defines abstract and concrete classes for computing similarity metrics between samples from two
distributions. The available metrics include Kullback-Leibler divergence, Wasserstein distance, Energy distance,
Mean Mahalanobis distance, Frechet Distance, Inception Score, Kernel Distances, Frechet Radiomic Distance,
Vendi Score and others.
Given the scope of the package, we identify the first distribution as real_dist and the second as synth_dist indicating
the distribution of the real data and the distribution of the synthetic data respectively.
It should be noted that the methods of the package can be generally applied to any kind of multivariate distributions.

Classes
-------
SimilarityMetric(abc.ABC)
    Abstract base class for defining similarity metrics.
KLDivergenceEstimation(SimilarityMetric)
    Concrete implementation of Kullback-Leibler divergence estimation.
WassersteinDistance(SimilarityMetric)
    Concrete implementation of the Wasserstein distance.
EnergyDistance(SimilarityMetric)
    Concrete implementation of the Energy distance.
MeanMahalanobisDistance(SimilarityMetric)
    Concrete implementation of the mean Mahalanobis distance.
FCNNAccuracyMetric(SimilarityMetric)
    Concrete implementation of an accuracy metric based on fully-connected neural networks.
InceptionScore()
    Evaluation metrics for generated images.
FrechetDistance(SimilarityMetric)
    Concrete implementation of the Frechet distance.
FrechetRadiomicDistance(SimilarityMetric)
    Concrete implementation of the Frechet Radiomic Distance (FRD).
KernelDistance(SimilarityMetric)
    Concrete implementation of the Kernel distance.
PRScore(SimilarityMetric)
    Concrete implementation of the Precision and Recall Scores.
VendiScore(SimilarityMetric)
    Concrete implementation of the Vendi Score for diversity evaluation.
SSIMMetric()
    Structural Similarity Index between image pairs.
MSSSIMMetric()
    Multi-Scale Structural Similarity Index between image pairs.
PSNRMetric()
    Peak Signal-to-Noise Ratio between image pairs.
LPIPSMetric()
    Learned Perceptual Image Patch Similarity between image pairs.

"""

import abc

import numpy
import numpy.linalg
import scipy.spatial as sci_sp
import scipy.stats as sci_stats
import scipy
import dcor
import pandas

import synthval.utilities
import pynever.strategies.training
import pynever.networks
import pynever.nodes
import sklearn.utils
import torch
import synthval.configs

# Nuevas importaciones para métricas de imágenes
from PIL import Image
from typing import List
import lpips
from skimage.metrics import structural_similarity


class SimilarityMetric(abc.ABC):
    """
    Abstract base class representing a generic similarity metric between two sets of samples originating from
    two multivariate distributions.
    Child classes must implement the concrete `calculate` method for computing the specific metric.

    """

    @abc.abstractmethod
    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Abstract method to compute a metric of similarity between two set of samples originating from two multivariate
        distribution real_dist and synth_dist.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the value (or values) of the metric.
        """

        raise NotImplementedError


class KLDivergenceEstimation(SimilarityMetric):
    """
    Similarity Metric computing an estimation of the Kullback-Leibler divergence based on the methodology proposed in
    the referenced paper. It should be noted that the algorithm used may cause a division-by-zero error if duplicates
    are present in the distributions considered.

    Attributes
    ----------
    drop_duplicates: bool, Optional
        Flag controlling if the duplicates in the distribution can be dropped automatically (default: True).

    References
    ----------
    Pérez-Cruz, F. - Kullback-Leibler divergence estimation of continuous distributions - IEEE International Symposium
    on Information Theory, 2008.

    """

    def __init__(self, drop_duplicates: bool = True):
        self.drop_duplicates = drop_duplicates
        SimilarityMetric.__init__(self)

    @staticmethod
    def __drop_common_duplicates(real_dist_df, synth_dist_df):
        real_dist_df = real_dist_df.reset_index(drop=True)
        synth_dist_df = synth_dist_df.reset_index(drop=True)
        synth_dist_df.index += real_dist_df.__len__()

        # Concatenate both DataFrames
        combined_df = pandas.concat([real_dist_df, synth_dist_df])

        # Drop all duplicate rows (including common ones)
        unique_df = combined_df.drop_duplicates(keep='first')

        # Separate back into two DataFrames
        real_dist_unique = unique_df[unique_df.index.isin(real_dist_df.index)].reset_index(drop=True)
        synth_dist_unique = unique_df[unique_df.index.isin(synth_dist_df.index)].reset_index(drop=True)

        return real_dist_unique, synth_dist_unique

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute an estimation of the Kullback-Leibler divergence between two set of samples originating from two
        multivariate distribution real_dist and synth_dist.
        El código estima la KL Divergence comparando, para cada imagen real, qué tan cerca está su vecino real más 
        próximo frente a su vecino sintético más próximo, usando búsquedas eficientes con KD-trees.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the estimated value of the Kullback-Leibler divergence.
        """

        if self.drop_duplicates:
            real_dist_df, synth_dist_df = KLDivergenceEstimation.__drop_common_duplicates(real_dist_df, synth_dist_df)

        real_dist = real_dist_df.values
        synth_dist = synth_dist_df.values

        n, d = real_dist.shape
        m, d_s = synth_dist.shape

        assert d == d_s

        # Build a KD tree representation of the samples and find the nearest neighbour
        # of each point in first_dist.

        p_tree = sci_sp.cKDTree(real_dist)
        q_tree = sci_sp.cKDTree(synth_dist)

        # Get the first two nearest neighbours for p_dist, since the closest one is the
        # sample itself.
        r = p_tree.query(real_dist, k=2, eps=.01, p=2)[0][:, 1]
        s = q_tree.query(real_dist, k=1, eps=.01, p=2)[0]

        # There is a mistake in the paper. In Eq. 14, the right side misses a negative sign
        # on the first term of the right hand side.
        return numpy.array(numpy.log(s / r).sum() * d / n + numpy.log(m / (n - 1.0)))
    



class WassersteinDistance(SimilarityMetric):
    """
    Similarity Metric computing the Wasserstein Distance.

    """

    def __init__(self):
        SimilarityMetric.__init__(self)

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute the Wasserstein Distance between two set of samples originating from two
        multivariate distribution real_dist and synth_dist.
        Wasserstein mide literalmente la "distancia mínima de transporte" para convertir una distribución en otra.
        Intuitivamente: “cuánto habría que mover la masa de una distribución para que coincida con la otra”.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the value of the Wasserstein Distance.
        """

        real_dist = real_dist_df.values
        synth_dist = synth_dist_df.values
        return numpy.array(sci_stats.wasserstein_distance_nd(real_dist, synth_dist))


class EnergyDistance(SimilarityMetric):
    """
    Similarity Metric computing the Energy Distance.

    """

    def __init__(self):
        SimilarityMetric.__init__(self)

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute the Energy Distance between two set of samples originating from two
        multivariate distribution real_dist and synth_dist.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the value of the Wasserstein Distance.
        """

        real_dist = real_dist_df.values
        synth_dist = synth_dist_df.values
        return numpy.array(dcor.energy_distance(real_dist, synth_dist))


class MeanMahalanobisDistance(SimilarityMetric):
    """
    Similarity Metric computing the mean of the estimated Mahalanobis Distances between all the samples
    of the real_dist distribution and the synth_dist distribution (the estimation is due to the use of the numpy.cov
    method to compute the covariance matrix of the synth_dist distribution).

    """

    def __init__(self):
        SimilarityMetric.__init__(self)

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute an estimation of the Mahalanobis Distance between two distributions as a mean of
        the Mahalanobis Distance computed over each sample of the first against the second.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the estimated mean Mahalanobis Distance.

        """

        real_dist = real_dist_df.values
        synth_dist = synth_dist_df.values

        covariance_matrix = numpy.cov(synth_dist, rowvar=False)
        mean_vector = numpy.mean(synth_dist, axis=0)

        m_distances = []
        for i in range(real_dist.shape[0]):
            m_distances.append(sci_sp.distance.mahalanobis(real_dist[i, :], mean_vector, covariance_matrix))

        m_distances = numpy.array(m_distances)
        return numpy.array(numpy.mean(m_distances))


class FCNNAccuracyMetric(SimilarityMetric):
    """
    Similarity Metric computing the Accuracy of a fully-connected neural networks trained to distinguish between the
    points belonging to the distributions real_dist and synth_dist.

    Attributes
    ----------
    test_percentage: float, Optional
        Percentage of the samples to use for the testing of the network, and therefore for computing the
        final metric (default: 0.2).
    rng_seed: int, Optional
        Random Generator seed used for numpy utilities (default: 0).
    network_params: dict, Optional
        Contains the relevant parameters needed to build the network. Refer to configs.DEFAULT_NETWORK_PARAMS for
        an example (default: configs.DEFAULT_NETWORK_PARAMS).
    training_params: dict, Optional
        Contains the relevant parameters needed to train the network. Refer to configs.DEFAULT_TRAINING_PARAMS for
        an example (default: configs.DEFAULT_TRAINING_PARAMS).
    testing_params: dict, Optional
        Contains the relevant parameters needed to test the network. Refer to configs.DEFAULT_TESTING_PARAMS for
        an example (default: configs.DEFAULT_TESTING_PARAMS).

    """

    def __init__(self, test_percentage: float = 0.2, rng_seed: int = 0,
                 network_params: dict = synthval.configs.DEFAULT_NETWORK_PARAMS,
                 training_params: dict = synthval.configs.DEFAULT_TRAINING_PARAMS,
                 testing_params: dict = synthval.configs.DEFAULT_TESTING_PARAMS):
        self.test_percentage = test_percentage
        self.rng_seed = rng_seed
        self.network_params = network_params
        self.training_params = training_params
        self.testing_params = testing_params

        SimilarityMetric.__init__(self)

    def __build_metric_network(self, input_dim, output_dim) -> pynever.networks.SequentialNetwork:
        num_hidden_neurons = self.network_params['num_hidden_neurons']
        network_id = self.network_params['network_id']
        pyn_net = pynever.networks.SequentialNetwork(network_id, "X")
        current_dim = input_dim
        for i in range(len(num_hidden_neurons)):
            hn_num = num_hidden_neurons[i]
            fc_node = pynever.nodes.FullyConnectedNode(f"FC_{i}", current_dim, hn_num)
            pyn_net.append_node(fc_node)
            current_dim = (hn_num,)

            relu_node = pynever.nodes.ReLUNode(f"ReLU_{i}", current_dim)
            pyn_net.append_node(relu_node)

        output_node = pynever.nodes.FullyConnectedNode(f"FC_out", current_dim, output_dim[0])
        pyn_net.append_node(output_node)

        return pyn_net

    def __train_metric_network(self, net, dataset: synthval.utilities.FeaturesDataset) -> \
            pynever.networks.SequentialNetwork:
        train_params = self.training_params
        optimizer_con = train_params["optimizer_con"]
        opt_params = train_params["opt_params"]
        labels = dataset.train_df["Label"].to_numpy(int)
        n_epochs = train_params["n_epochs"]
        validation_percentage = train_params["validation_percentage"]
        train_batch_size = train_params["train_batch_size"]
        validation_batch_size = train_params["validation_batch_size"]
        r_split = train_params["r_split"]
        scheduler_con = train_params["scheduler_con"]
        sch_params = train_params["sch_params"]
        precision_metric = train_params["precision_metric"]
        network_transform = train_params["network_transform"]
        device = train_params["device"]
        train_patience = train_params["train_patience"]
        checkpoints_root = train_params["checkpoints_root"]
        verbose_rate = train_params["verbose_rate"]
        c_weights = sklearn.utils.class_weight.compute_class_weight("balanced", classes=numpy.unique(labels), y=labels)
        c_weights = numpy.float32(c_weights)
        loss_function = torch.nn.CrossEntropyLoss(weight=torch.from_numpy(c_weights).to(device))

        trainer = pynever.strategies.training.PytorchTraining(optimizer_con=optimizer_con,
                                                              opt_params=opt_params,
                                                              loss_function=loss_function,
                                                              n_epochs=n_epochs,
                                                              validation_percentage=validation_percentage,
                                                              train_batch_size=train_batch_size,
                                                              validation_batch_size=validation_batch_size,
                                                              r_split=r_split,
                                                              scheduler_con=scheduler_con,
                                                              sch_params=sch_params,
                                                              precision_metric=precision_metric,
                                                              network_transform=network_transform,
                                                              device=device,
                                                              train_patience=train_patience,
                                                              checkpoints_root=checkpoints_root,
                                                              verbose_rate=verbose_rate)

        trained_net = trainer.train(net, dataset)
        return trained_net

    def __test_metric_network(self, net, dataset: synthval.utilities.FeaturesDataset) -> float:
        test_params = self.testing_params
        metric = test_params["metric"]
        metric_params = test_params["metric_params"]
        test_batch_size = test_params["test_batch_size"]
        device = test_params["device"]

        tester = pynever.strategies.training.PytorchTesting(metric=metric,
                                                            metric_params=metric_params,
                                                            test_batch_size=test_batch_size,
                                                            device=device,
                                                            save_results=True)

        dataset.train_mode = False
        test_loss = tester.test(net, dataset)
        return test_loss

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute the Accuracy of a fully-connected neural networks trained to distinguish between the
        points belonging to the distributions real_dist and synth_dist.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the final accuracy computed on the test set.

        """

        dataset = synthval.utilities.FeaturesDataset(real_dist_df, synth_dist_df, self.test_percentage, self.rng_seed)
        input_dim = dataset.__getitem__(0)[0].shape
        output_dim = (2,)

        net = self.__build_metric_network(input_dim, output_dim)
        trained_net = self.__train_metric_network(net, dataset)

        dataset.train_mode = False
        final_accuracy = 1 - self.__test_metric_network(trained_net, dataset)
        return numpy.array(final_accuracy)


class InceptionScore:
    """
    Class for computing the Inception Score over a set of probabilities.

    The Inception Score measures the quality of images generated by generative models (such as GANs) by evaluating the
    entropy of predictions made by the Inception model. Higher scores correspond to generated images that are both
    diverse and sharp. As suggested by the authors of the reference paper, this metric should be computed over a
    sufficiently large number of samples (at least 50,000).

    Attributes
    ----------
    num_splits : int, Optional
        Number of splits to use for the probabilities. This is used to compute the score on different subsets of
        the data and obtain a more robust estimate of the score (default: 10).

    References
    ----------
    Tim Salimans, Ian Goodfellow, Wojciech Zaremba, Vicki Cheung, Alec Radford, Xi Chen - Improved Techniques for
    Training GANs - Annual Conference on Neural Information Processing Systems, 2016.

    """

    def __init__(self, num_splits: int = 10):
        self.num_splits = num_splits

    def calculate(self, probabilities_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute the Inception Score over the provided probabilities.

        The score is computed by evaluating the Kullback-Leibler (KL) divergence between the conditional class
        distribution for each generated image and the marginal class distribution across the dataset. The exponential
        of the average KL divergence is the Inception Score. The mean and standard deviation of the score are calculated
        over multiple splits of the data for robustness.


        Parameters
        ----------
        probabilities_df : pandas.DataFrame
            DataFrame containing the predicted class probabilities for each generated sample. The probabilities are
            typically obtained from a pre-trained Inception model.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the mean and the standard deviation of the computed Inception Scores across the splits.

        """

        # Convert the DataFrame to a NumPy array for processing
        probabilities = probabilities_df.to_numpy()
        num_probabilities = probabilities.shape[0]

        # List to store scores computed over each split
        scores = []

        # Calculate the score for each subset of data (split for robustness)
        for i in range(self.num_splits):
            # Select a subset of the data based on the current split
            subset = probabilities[
                i * num_probabilities // self.num_splits : (i + 1) * num_probabilities // self.num_splits
            ]

            # Compute the KL divergence for the current subset
            # KL(real_dist(y|x) || real_dist(y)) where real_dist(y|x) is the per-sample probability and real_dist(y)
            # is the marginal probability
            kl_divergence = subset * (numpy.log(subset) - numpy.log(numpy.mean(subset, axis=0, keepdims=True)))

            # Average the KL divergence for the subset and exponentiate the result to get the Inception Score
            kl_mean = numpy.mean(numpy.sum(kl_divergence, axis=1))
            scores.append(numpy.exp(kl_mean))

        # Compute the mean and standard deviation of the Inception Scores across all splits
        score_mean = float(numpy.mean(scores))
        score_std = float(numpy.std(scores))

        return numpy.array([score_mean, score_std])


class FrechetDistance(SimilarityMetric):
    """
    Similarity Metric that computes the Frechet distance (also known as Fréchet Inception Distance) between two
    distributions by comparing their means and covariances.

    When applied to features extracted from the last average pooling layer of the Inception model (e.g., those provided
    by synthval.features_extraction.InceptionExtractor), it corresponds to the standard Frechet Inception Distance.


    Attributes
    ----------
    eps : float, Optional
        Small offset added to the covariance matrices to handle numerical issues such as matrix singularity
        (default: 1e-6).


    References
    ----------
    Martin Heusel, Hubert Ramsauer, Thomas Unterthiner, Bernhard Nessler, Sepp Hochreiter - GANs Trained by a Two
    Time-Scale Update Rule Converge to a Local Nash Equilibrium - Annual Conference on Neural Information
    Processing Systems, 2016.

    """

    def __init__(self, eps: float = 1e-6):
        SimilarityMetric.__init__(self)
        self.eps = eps

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute the Frechet distance between two distributions by comparing the mean and covariance of the samples
        provided.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the Frechet Distance.

        """

        # Convert dataframes to NumPy arrays for computation
        real_dist = real_dist_df.to_numpy()
        synth_dist = synth_dist_df.to_numpy()

        # Compute the mean of the samples for both distributions
        mean_real_dist = numpy.mean(real_dist, axis=0)
        mean_synth_dist = numpy.mean(synth_dist, axis=0)

        # Compute the covariance matrices for both distributions
        cov_real_dist = numpy.cov(real_dist, rowvar=False)
        cov_synth_dist = numpy.cov(synth_dist, rowvar=False)

        # Compute the difference between the means of the two distributions
        mean_diff = mean_synth_dist - mean_real_dist

        # Compute the square root of the product of the covariance matrices
        # Note: The function returns both the matrix and a flag; we only need the matrix here
        cov_mean, _ = scipy.linalg.sqrtm(numpy.dot(cov_synth_dist, cov_real_dist), disp=False)

        # Handle potential numerical issues (e.g., if cov_mean has non-finite values)
        if not numpy.isfinite(cov_mean).all():
            # If cov_mean is not finite, add a small offset (eps) to the diagonal of the covariance matrices
            offset = numpy.eye(cov_synth_dist.shape[0]) * self.eps
            cov_mean = scipy.linalg.sqrtm(numpy.dot(cov_synth_dist + offset, cov_real_dist + offset))

        # If there are small imaginary components due to numerical errors, discard the imaginary part
        if numpy.iscomplexobj(cov_mean):
            cov_mean = cov_mean.real

        # Compute the trace of the square root of the product of the covariance matrices
        tr_cov_mean = numpy.trace(cov_mean)

        # Calculate the Frechet distance using the formula:
        # ||mean_diff||^2 + Tr(cov_p) + Tr(cov_q) - 2 * Tr(sqrt(cov_p * cov_q))
        f_dist = (numpy.dot(mean_diff, mean_diff)  # Squared difference of the means
                  + numpy.trace(cov_synth_dist)  # Trace of the covariance of synth_dist
                  + numpy.trace(cov_real_dist)  # Trace of the covariance of real_dist
                  - 2 * tr_cov_mean)  # 2 times the trace of the product of the covariances

        return numpy.array(f_dist)




class FrechetRadiomicDistance(SimilarityMetric):
    """
    Similarity Metric that computes the Frechet Radiomic Distance (FRD) between two distributions
    by comparing their means and covariances, specifically designed for radiomic features.

    The Frechet Radiomic Distance extends the Frechet distance concept to radiomic feature spaces,
    providing a comprehensive measure of the distance between real and synthetic radiomic feature
    distributions. This metric is particularly useful for evaluating the quality of synthetically
    generated medical images based on their radiomic characteristics.

    Attributes
    ----------
    eps : float, Optional
        Small offset added to the covariance matrices to handle numerical issues such as matrix singularity
        (default: 1e-6).
    normalize : bool, Optional
        Whether to normalize features before computing the metric (default: True).

    References
    ----------
    Vallières, M., Zwanenburg, A., Buda, A., et al. - The Importance of Standardization for Radiomic
    Studies - Radiotherapy and Oncology, 2015.
    Heusel, M., Ramsauer, H., Unterthiner, T., et al. - GANs Trained by a Two Time-Scale Update Rule
    Converge to a Local Nash Equilibrium - Neural Information Processing Systems, 2016.

    """

    def __init__(self, eps: float = 1e-6, normalize: bool = True):
        SimilarityMetric.__init__(self)
        self.eps = eps
        self.normalize = normalize

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute the Frechet Radiomic Distance between two distributions by comparing the mean and covariance
        of the radiomic features provided.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist (real radiomic features).
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist (synthetic radiomic features).

        Returns
        -------
        numpy.ndarray
            A numpy array containing the Frechet Radiomic Distance.

        """

        # Convert dataframes to NumPy arrays for computation
        real_dist = real_dist_df.to_numpy()
        synth_dist = synth_dist_df.to_numpy()

        # Normalize features if requested (z-score normalization):
        # cada feature de real_dist té mitjana 0 i desviació estàndard 1

        if self.normalize:
            real_mean = numpy.mean(real_dist, axis=0)
            real_std = numpy.std(real_dist, axis=0)
            # Avoid division by zero
            real_std[real_std == 0] = 1.0
            real_dist = (real_dist - real_mean) / real_std

            synth_mean = numpy.mean(synth_dist, axis=0)
            synth_std = numpy.std(synth_dist, axis=0)
            synth_std[synth_std == 0] = 1.0
            synth_dist = (synth_dist - synth_mean) / synth_std

        # Compute the mean of the samples for both distributions
        mean_real_dist = numpy.mean(real_dist, axis=0)
        mean_synth_dist = numpy.mean(synth_dist, axis=0)

        # Compute the covariance matrices for both distributions
        cov_real_dist = numpy.cov(real_dist, rowvar=False)
        cov_synth_dist = numpy.cov(synth_dist, rowvar=False)

        # Handle 1D case where cov returns a scalar
        if cov_real_dist.ndim == 0:
            cov_real_dist = numpy.array([[cov_real_dist]])
        if cov_synth_dist.ndim == 0:
            cov_synth_dist = numpy.array([[cov_synth_dist]])

        # Compute the difference between the means of the two distributions
        mean_diff = mean_synth_dist - mean_real_dist

        # Add small offset to diagonal to ensure positive definiteness
        offset = numpy.eye(cov_synth_dist.shape[0]) * self.eps
        cov_real_dist_reg = cov_real_dist + offset
        cov_synth_dist_reg = cov_synth_dist + offset

        # Compute the square root of the product of the covariance matrices
        try:
            cov_mean, _ = scipy.linalg.sqrtm(numpy.dot(cov_synth_dist_reg, cov_real_dist_reg), disp=False)
        except numpy.linalg.LinAlgError:
            # Fallback: use eigenvalue decomposition for more numerical stability
            eigvals_real, eigvecs_real = numpy.linalg.eigh(cov_real_dist_reg)
            eigvals_synth, eigvecs_synth = numpy.linalg.eigh(cov_synth_dist_reg)
            eigvals_real[eigvals_real < 0] = 0
            eigvals_synth[eigvals_synth < 0] = 0
            cov_mean = eigvecs_synth @ numpy.diag(numpy.sqrt(eigvals_synth)) @ \
                       eigvecs_synth.T @ eigvecs_real @ numpy.diag(numpy.sqrt(eigvals_real)) @ eigvecs_real.T

        # Handle potential numerical issues (e.g., if cov_mean has non-finite values)
        if not numpy.isfinite(cov_mean).all():
            # Use a more robust approach with larger offset
            offset = numpy.eye(cov_synth_dist.shape[0]) * (self.eps * 100)
            cov_mean, _ = scipy.linalg.sqrtm(numpy.dot(cov_synth_dist + offset, cov_real_dist + offset), disp=False)

        # If there are small imaginary components due to numerical errors, discard the imaginary part
        if numpy.iscomplexobj(cov_mean):
            cov_mean = cov_mean.real

        # Compute the trace of the square root of the product of the covariance matrices
        tr_cov_mean = numpy.trace(cov_mean)

        # Calculate the Frechet Radiomic Distance using the formula:
        # ||mean_diff||^2 + Tr(cov_p) + Tr(cov_q) - 2 * Tr(sqrt(cov_p * cov_q))
        frd = (numpy.dot(mean_diff, mean_diff)  # Squared difference of the means
               + numpy.trace(cov_synth_dist)  # Trace of the covariance of synth_dist
               + numpy.trace(cov_real_dist)  # Trace of the covariance of real_dist
               - 2 * tr_cov_mean)  # 2 times the trace of the product of the covariances

        return numpy.array(frd)


class KernelDistance(SimilarityMetric):
    """
    Similarity Metric that computes the Kernel distance between two distributions using provided samples.

    If the features extracted are from the last average pooling layer of the Inception model (e.g., from
    synthval.features_extraction.InceptionExtractor), this metric corresponds to the standard Kernel Inception
    Distance (KID).

    Attributes
    ----------
    max_samples: int, Optional
        Max number of samples to consider in the computation. To use in the case of limited time or hardware
        capabilities (default: 1000000).
    num_subsets: int, Optional
        Number of subset to use for calculating the Kernel distance (default: 100).
    max_subset_size: int, Optional
        Maximum size of each subset (default: 1000).

    References
    ----------
    Mikolaj Binkowski, Danica J. Sutherland, Michael Arbel, Arthur Gretton - Demystifying MMD GANs - 6th International
    Conference on Learning Representations, 2018.

    """

    def __init__(self, max_samples: int = 1000000, num_subsets: int = 100, max_subset_size: int = 1000):
        SimilarityMetric.__init__(self)
        self.max_samples = max_samples
        self.num_subsets = num_subsets
        self.max_subset_size = max_subset_size

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute the Kernel distance between two distributions using the samples
        provided.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the Kernel Distance.

        """

        # Convert the dataframes to NumPy arrays for computation
        real_dist = real_dist_df.to_numpy()
        synth_dist = synth_dist_df.to_numpy()

        # Limit the number of samples for both distributions to max_samples if needed
        if real_dist.shape[0] > self.max_samples:
            selected_indices = numpy.random.choice(real_dist.shape[0], self.max_samples, replace=False)
            real_dist = real_dist[selected_indices]

        if synth_dist.shape[0] > self.max_samples:
            selected_indices = numpy.random.choice(synth_dist.shape[0], self.max_samples, replace=False)
            synth_dist = synth_dist[selected_indices]

        # Number of features (dimensions) in the samples
        num_features = real_dist.shape[1]

        # Determine the subset size for kernel computation (limited by max_subset_size)
        subset_size = min(min(real_dist.shape[0], synth_dist.shape[0]), self.max_subset_size)

        # Initialize accumulator for the kernel distance computation
        total_kernel_distance = 0

        # Perform the Kernel distance computation over multiple subsets
        for _ in range(self.num_subsets):
            # Randomly sample subsets from both distributions
            subset_p = real_dist[numpy.random.choice(real_dist.shape[0], subset_size, replace=False)]
            subset_q = synth_dist[numpy.random.choice(synth_dist.shape[0], subset_size, replace=False)]

            # Compute pairwise distances between samples within subsets
            # Matrix operations for subsets of real_dist and synth_dist
            kernel_aa = (subset_p @ subset_p.T / num_features + 1) ** 3  # Kernel for real_dist
            kernel_bb = (subset_q @ subset_q.T / num_features + 1) ** 3  # Kernel for synth_dist
            kernel_ab = (subset_p @ subset_q.T / num_features + 1) ** 3  # Kernel between real_dist and synth_dist

            # Sum over the elements of kernel matrices, excluding diagonal elements
            total_kernel_distance += (
                    (kernel_aa.sum() - numpy.diag(kernel_aa).sum()) / (subset_size - 1)  # Within real_dist
                    + (kernel_bb.sum() - numpy.diag(kernel_bb).sum()) / (subset_size - 1)  # Within synth_dist
                    - 2 * kernel_ab.sum() / subset_size  # Between real_dist and synth_dist
            )

        # Compute the final kernel distance by averaging across all subsets
        kernel_distance = total_kernel_distance / self.num_subsets / subset_size
        return numpy.array(kernel_distance)


class PRScores(SimilarityMetric):
    """
    A Similarity Metric class that computes the Precision and Recall scores between two distributions
    (real_dist and synth_dist).

    Attributes
    ----------
    row_batch_size: int, optional
        Size of the row batches used when computing pairwise distances. This provides a trade-off between memory
        usage and performance (default: 25000).
    col_batch_size: int, optional
        Size of the column batches used for computing pairwise distances (default: 50000).
    num_nearest_n: int, optional
        Number of nearest neighbors used to estimate the manifold. The manifold is used for computing precision
        and recall (default: 2).

    References
    ----------
    Tuomas Kynkäänniemi, Tero Karras, Samuli Laine, Jaakko Lehtinen, Timo Aila - Improved Precision and Recall
    Metric for Assessing Generative Models - Annual Conference on Neural Information Processing Systems, 2019.

    """

    def __init__(self, row_batch_size: int = 25000, col_batch_size: int = 50000, num_nearest_n: int = 3):
        SimilarityMetric.__init__(self)
        self.row_batch_size = row_batch_size
        self.col_batch_size = col_batch_size
        self.num_nearest_n = num_nearest_n

        # Detect if CUDA or MPS (Apple Silicon) is available and default to CPU if not
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        else:
            self.device = torch.device("cpu")

    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute Precision and Recall metrics between two distributions.

        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            DataFrame containing samples from distribution real_dist.
        synth_dist_df : pandas.DataFrame
            DataFrame containing samples from distribution synth_dist.

        Returns
        -------
        numpy.ndarray
            A numpy array containing the Precision and the Recall metrics between distribution real_dist and synth_dist.
        """

        # Convert DataFrames to NumPy arrays for distance computation
        real_dist = real_dist_df.to_numpy()
        synth_dist = synth_dist_df.to_numpy()

        results = {}

        # Compute precision and recall in two passes:
        for name, manifold, probes in [('precision', real_dist, synth_dist),
                                       ('recall', synth_dist, real_dist)]:
            kth = []  # To store the k-th nearest distances for manifold points

            # Compute the slices for numpy.split, as the manifold could be not divisible for row_batch_size.
            manifold_full_slices = manifold.shape[0] // self.row_batch_size
            manifold_split_indexes = [x * self.row_batch_size for x in range(1, manifold_full_slices + 1)]

            # Process manifold in batches to control memory usage
            for manifold_batch in numpy.split(manifold, manifold_split_indexes):
                # Compute pairwise distances between batches, using available GPU/CPU/MPS
                dist = self.__compute_distances(
                    row_features=torch.tensor(manifold_batch, dtype=torch.float32).to(self.device),
                    col_features=torch.tensor(manifold, dtype=torch.float32).to(self.device),
                    col_batch_size=self.col_batch_size
                )

                # Check if we are on MPS and move to CPU to compute kthvalue
                if self.device.type == "mps":
                    kth_cpu = dist.to(torch.float32).cpu().kthvalue(self.num_nearest_n + 1).values.to(torch.float16)
                    kth.append(kth_cpu.to(self.device))
                else:
                    kth.append(dist.to(torch.float32).kthvalue(self.num_nearest_n + 1).values.to(torch.float16))

            # Concatenate k-th nearest distances for all batches
            kth = torch.cat(kth)

            # To store the boolean results of whether points in probes are within the manifold's
            # k-th nearest distance
            pred = []

            # Compute the slices for numpy.split, as the probes could be not divisible for row_batch_size.
            probes_full_slices = probes.shape[0] // self.row_batch_size
            probes_split_indexes = [x * self.row_batch_size for x in range(1, probes_full_slices + 1)]

            # Process probe data in batches as well
            for probes_batch in numpy.split(probes, probes_split_indexes):
                dist = self.__compute_distances(
                    row_features=torch.tensor(probes_batch, dtype=torch.float32).to(self.device),
                    col_features=torch.tensor(manifold, dtype=torch.float32).to(self.device),
                    col_batch_size=self.col_batch_size
                )
                # Check if any distance is within the k-th nearest neighbors
                pred.append((dist <= kth).any(dim=1))

            # Calculate the mean of the boolean results (True means within k-nearest distance, thus a "hit")
            results[name] = float(torch.cat(pred).to(torch.float32).mean())

        # Return precision and recall
        return numpy.array([results['precision'], results['recall']])

    @staticmethod
    def __compute_distances(row_features, col_features, col_batch_size):
        """
        Compute pairwise distances between row and column features using batches to optimize memory usage.

        Parameters
        ----------
        row_features : torch.Tensor
            Tensor of feature vectors representing the rows.
        col_features : torch.Tensor
            Tensor of feature vectors representing the columns.
        col_batch_size : int
            Size of the column batches for computing distances.

        Returns
        -------
        dist_batches : torch.Tensor
            Tensor of pairwise distances.
        """

        # Get the number of columns (features in the distribution)
        num_cols = col_features.shape[0]

        # Calculate the number of column batches needed
        num_batches = (num_cols - 1) // col_batch_size + 1

        # Split columns into batches
        col_batches = torch.split(col_features, col_batch_size)

        dist_batches = []

        # Loop through column batches processed by the GPU/CPU/MPS
        for col_batch in col_batches:
            # Compute pairwise distances between row features and column batch
            dist_batch = torch.cdist(row_features.unsqueeze(0), col_batch.unsqueeze(0))[0]
            dist_batches.append(dist_batch)

        # Concatenate the distance batches along columns
        return torch.cat(dist_batches, dim=1)


# ============================================================================
# NUEVAS MÉTRICAS PARA IMÁGENES
# ============================================================================


class SSIMMetric:
    """
    Similarity Metric computing the mean Structural Similarity Index (SSIM)
    between paired images loaded from file paths.
    
    Note: This metric requires image file paths, not feature vectors.
    """

    def __init__(self, data_range: float = 1.0):
        self.data_range = data_range

    @staticmethod
    def _load_image_as_array(image_path: str) -> numpy.ndarray:
        """Load image and convert to numpy array normalized to [0, 1]."""
        img = Image.open(image_path).convert('L')  # Convert to grayscale
        img_array = numpy.array(img, dtype=numpy.float32) / 255.0
        return img_array

    def calculate_from_paths(self, real_image_paths: List[str], 
                            synth_image_paths: List[str]) -> numpy.ndarray:
        """
        Calculate SSIM between pairs of images.
        
        Parameters
        ----------
        real_image_paths : List[str]
            List of paths to real images.
        synth_image_paths : List[str]
            List of paths to synthetic images.
            
        Returns
        -------
        numpy.ndarray
            Mean SSIM across all image pairs.
        """
        assert len(real_image_paths) == len(synth_image_paths), \
            "Must have same number of real and synthetic images"
        
        scores = []
        for real_path, synth_path in zip(real_image_paths, synth_image_paths):
            real_img = self._load_image_as_array(real_path)
            synth_img = self._load_image_as_array(synth_path)

            # Assert same shape (resize should be handled externally)
            assert real_img.shape == synth_img.shape, \
                f"Images must have same shape. Got real={real_img.shape}, synth={synth_img.shape}"

            score = structural_similarity(real_img, synth_img, data_range=self.data_range)
            scores.append(score)
        
        return numpy.array(numpy.mean(scores))


class MSSSIMMetric:
    """
    Similarity Metric computing the mean Multi-Scale SSIM (MS-SSIM)
    between paired images loaded from file paths.
    
    Note: This metric requires image file paths, not feature vectors.
    """

    def __init__(self, data_range: float = 1.0):
        self.data_range = data_range

    @staticmethod
    def _load_image_as_array(image_path: str) -> numpy.ndarray:
        """Load image and convert to numpy array normalized to [0, 1]."""
        img = Image.open(image_path).convert('L')
        img_array = numpy.array(img, dtype=numpy.float32) / 255.0
        return img_array

    def calculate_from_paths(self, real_image_paths: List[str], 
                            synth_image_paths: List[str]) -> numpy.ndarray:
        """
        Calculate MS-SSIM between pairs of images.
        
        Parameters
        ----------
        real_image_paths : List[str]
            List of paths to real images.
        synth_image_paths : List[str]
            List of paths to synthetic images.
            
        Returns
        -------
        numpy.ndarray
            Mean MS-SSIM across all image pairs.
        """
        assert len(real_image_paths) == len(synth_image_paths), \
            "Must have same number of real and synthetic images"
        
        scores = []
        for real_path, synth_path in zip(real_image_paths, synth_image_paths):
            real_img = self._load_image_as_array(real_path)
            synth_img = self._load_image_as_array(synth_path)

            # Assert same shape (resize should be handled externally)
            assert real_img.shape == synth_img.shape, \
                f"Images must have same shape. Got real={real_img.shape}, synth={synth_img.shape}"

            score = structural_similarity(
                real_img, synth_img,
                data_range=self.data_range,
                gaussian_weights=True,
                use_sample_covariance=False
            )

            scores.append(score)
        
        return numpy.array(numpy.mean(scores))


class PSNRMetric:
    """
    Similarity Metric computing the mean Peak Signal-to-Noise Ratio (PSNR)
    between paired images loaded from file paths.
    
    Note: This metric requires image file paths, not feature vectors.
    """

    def __init__(self, max_val: float = 1.0):
        self.max_val = max_val

    @staticmethod
    def _load_image_as_array(image_path: str) -> numpy.ndarray:
        """Load image and convert to numpy array normalized to [0, 1]."""
        img = Image.open(image_path).convert('L')
        img_array = numpy.array(img, dtype=numpy.float32) / 255.0
        return img_array

    def calculate_from_paths(self, real_image_paths: List[str], 
                            synth_image_paths: List[str]) -> numpy.ndarray:
        """
        Calculate PSNR between pairs of images.
        
        Parameters
        ----------
        real_image_paths : List[str]
            List of paths to real images.
        synth_image_paths : List[str]
            List of paths to synthetic images.
            
        Returns
        -------
        numpy.ndarray
            Mean PSNR across all image pairs.
        """
        assert len(real_image_paths) == len(synth_image_paths), \
            "Must have same number of real and synthetic images"
        
        psnr_values = []
        for real_path, synth_path in zip(real_image_paths, synth_image_paths):
            real_img = self._load_image_as_array(real_path)
            synth_img = self._load_image_as_array(synth_path)

            # Assert same shape (resize should be handled externally)
            assert real_img.shape == synth_img.shape, \
                f"Images must have same shape. Got real={real_img.shape}, synth={synth_img.shape}"

            mse = numpy.mean((real_img - synth_img) ** 2)

            if mse == 0:
                psnr = 100.0  # Perfect match
            else:
                psnr = 10 * numpy.log10((self.max_val ** 2) / mse)
            
            psnr_values.append(psnr)
        
        return numpy.array(numpy.mean(psnr_values))


class VendiScore(SimilarityMetric):
    """
    Similarity Metric computing the Vendi Score, which measures the diversity
    of a set of samples based on the eigenvalue spectrum of the Gram matrix.
    
    The Vendi Score is useful for evaluating the diversity of synthetic samples
    relative to real samples. Higher scores indicate greater diversity.
    
    Attributes
    ----------
    normalize : bool, Optional
        Whether to normalize features before computing the metric (default: True).
    
    References
    ----------
    Gidi, T., Heyes, R., Lakshminarayanan, B., & Jenik, R. (2022)
    The Vendi Score: A Diversity Evaluation Metric for Machine Learning.
    
    """
    
    def __init__(self, normalize: bool = True):
        SimilarityMetric.__init__(self)
        self.normalize = normalize
    
    def calculate(self, real_dist_df: pandas.DataFrame, synth_dist_df: pandas.DataFrame) -> numpy.ndarray:
        """
        Compute the Vendi Score for synthetic samples compared to real samples.
        
        Parameters
        ----------
        real_dist_df : pandas.DataFrame
            Set of samples representing distribution real_dist.
        synth_dist_df : pandas.DataFrame
            Set of samples representing distribution synth_dist.
        
        Returns
        -------
        numpy.ndarray
            A numpy array containing the Vendi Score for synthetic samples.
        """
        
        # Convert to numpy arrays
        synth_dist = synth_dist_df.to_numpy()
        
        # Normalize if requested
        if self.normalize:
            synth_mean = numpy.mean(synth_dist, axis=0)
            synth_std = numpy.std(synth_dist, axis=0)
            synth_std[synth_std == 0] = 1.0
            synth_dist = (synth_dist - synth_mean) / synth_std
        
        # Compute Gram matrix (normalized)
        gram = numpy.dot(synth_dist, synth_dist.T) / synth_dist.shape[1]
        
        # Compute eigenvalues
        eigenvalues = numpy.linalg.eigvalsh(gram)
        
        # Remove negative eigenvalues due to numerical errors
        eigenvalues = numpy.maximum(eigenvalues, 0)
        
        # Normalize eigenvalues to sum to 1
        eigenvalues_sum = numpy.sum(eigenvalues)
        if eigenvalues_sum > 0:
            eigenvalues = eigenvalues / eigenvalues_sum
        else:
            return numpy.array(0.0)
        
        # Compute Vendi Score using exponential of Shannon entropy
        # VS = exp(-sum(p_i * log(p_i))) where p_i are normalized eigenvalues
        vendi_score = 0.0
        for eig in eigenvalues:
            if eig > 1e-10:  # Avoid log(0)
                vendi_score -= eig * numpy.log(eig)
        
        vendi_score = numpy.exp(vendi_score)
        
        return numpy.array(vendi_score)


class LPIPSMetric:
    """
    Similarity Metric computing the mean LPIPS perceptual distance
    between paired images loaded from file paths.
    
    Note: This metric requires image file paths, not feature vectors.
    """

    def __init__(self, net: str = "alex", device: str = None):
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"

        self.device = torch.device(device)
        self.model = lpips.LPIPS(net=net).to(self.device)
        self.model.eval()

    @staticmethod
    def _load_image_as_array(image_path: str) -> numpy.ndarray:
        """Load image and convert to numpy array normalized to [0, 1]."""
        img = Image.open(image_path).convert('L')
        img_array = numpy.array(img, dtype=numpy.float32) / 255.0
        return img_array

    def calculate_from_paths(self, real_image_paths: List[str], 
                            synth_image_paths: List[str]) -> numpy.ndarray:
        """
        Calculate LPIPS between pairs of images.
        
        Parameters
        ----------
        real_image_paths : List[str]
            List of paths to real images.
        synth_image_paths : List[str]
            List of paths to synthetic images.
            
        Returns
        -------
        numpy.ndarray
            Mean LPIPS distance across all image pairs.
        """
        assert len(real_image_paths) == len(synth_image_paths), \
            "Must have same number of real and synthetic images"
        
        scores = []
        
        for real_path, synth_path in zip(real_image_paths, synth_image_paths):
            real_img = self._load_image_as_array(real_path)
            synth_img = self._load_image_as_array(synth_path)

            # Assert same shape (resize should be handled externally)
            assert real_img.shape == synth_img.shape, \
                f"Images must have same shape. Got real={real_img.shape}, synth={synth_img.shape}"
            
            # Convert to tensors [1, 1, H, W]
            real_tensor = torch.from_numpy(real_img).unsqueeze(0).unsqueeze(0).to(self.device,  dtype=torch.float32)
            synth_tensor = torch.from_numpy(synth_img).unsqueeze(0).unsqueeze(0).to(self.device,  dtype=torch.float32)
            
            # Repeat grayscale to 3 channels for LPIPS
            real_tensor = real_tensor.repeat(1, 3, 1, 1)
            synth_tensor = synth_tensor.repeat(1, 3, 1, 1)
            
            # Normalize to [-1, 1] range
            real_tensor = real_tensor * 2.0 - 1.0
            synth_tensor = synth_tensor * 2.0 - 1.0
            
            with torch.no_grad():
                distance = self.model(real_tensor, synth_tensor).item()
            
            scores.append(distance)
        
        return numpy.array(numpy.mean(scores))


class FrechetRadiomicsDistanceFromFolders:
    """
    Compute Frechet Radiomics Distance directly from image folders.
    
    This class integrates with the frd-score package to compute FRD by:
    1. Extracting radiomic features from images in each folder
    2. Computing Frechet distance between radiomic feature distributions
    3. Returning the log-transformed distance
    
    This is an image-based approach (not feature-vector based) that works
    directly on image folders.
    
    Attributes
    ----------
    parallelize : bool, Optional
        Whether to parallelize radiomics extraction (default: True).
    force_compute_fresh : bool, Optional
        Whether to recompute radiomics even if already cached (default: False).
    
    References
    ----------
    Based on the frd-score package: https://github.com/RichardObi/frd-score
    """
    
    def __init__(self, parallelize: bool = True, force_compute_fresh: bool = False):
        self.parallelize = parallelize
        self.force_compute_fresh = force_compute_fresh
    
    def calculate_from_folders(self, image_folder1: str, image_folder2: str) -> numpy.ndarray:
        """
        Compute FRD between two image folders using radiomic features.
        
        Parameters
        ----------
        image_folder1 : str
            Path to the first image folder (real images).
        image_folder2 : str
            Path to the second image folder (synthetic images).
        
        Returns
        -------
        numpy.ndarray
            The log-transformed Frechet Radiomics Distance.
        """
        import sys
        import os
        
        # Add frd-score to path to import compute_frd (use absolute path)
        frd_score_path = os.path.abspath(os.path.join(os.path.dirname(__file__), '..')) 
        frd_score_path = os.path.join(frd_score_path, 'frd_score', 'frd_v1')

        if not os.path.isdir(frd_score_path):
            raise ImportError(
                f"frd_score path not found: {frd_score_path}. "
                "Ensure the repository 'frd_score/frd_v1' exists relative to the project root."
            )

        if frd_score_path not in sys.path:
            sys.path.insert(0, frd_score_path)

        try:
            from frd_score.frd_v1.compute_frd import main as compute_frd_main
        except Exception as imp_e:
            raise ImportError(
                f"Failed to import compute_frd from {frd_score_path}: {imp_e}"
            )
        
        # Call compute_frd main function
        frd = compute_frd_main(
            image_folder1=image_folder1,
            image_folder2=image_folder2,
            force_compute_fresh=self.force_compute_fresh,
            interpret=True,
            parallelize=self.parallelize
        )
        
        return numpy.array(frd)
