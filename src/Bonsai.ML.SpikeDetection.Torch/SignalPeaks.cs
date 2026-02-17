using TorchSharp;
using static TorchSharp.torch;
using System.Linq;
using System.Collections.Generic;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents the detected peaks in a signal, including their waveforms, locations, and indices.
/// </summary>
public readonly struct SignalPeaks(List<Tensor> waveforms, Tensor mask, List<Tensor> indices)
{
    /// <summary>
    /// Gets a list of tensors containing the waveforms of detected peaks in the signal, where each tensor corresponds to detected peaks on each channel and has shape (numPeaks, numSamplesPerPeak).
    /// </summary>
    public List<Tensor> Waveforms => waveforms;

    /// <summary>
    /// Gets a boolean mask indicating the locations of detected peaks in the signal.
    /// </summary>
    public Tensor Mask => mask;

    /// <summary>
    /// Gets a list of tensors containing the indices of detected peaks for each channel in the signal.
    /// </summary>
    public List<Tensor> Indices => indices;

    /// <summary>
    /// Gets the total count of detected peaks across all channels in the signal.
    /// </summary>
    public long Count => indices.Sum(idx => idx.size(0));

    /// <inheritdoc/>
    public override string ToString()
    {
        return $"SignalPeaks(Count: {Count})";
    }
}
