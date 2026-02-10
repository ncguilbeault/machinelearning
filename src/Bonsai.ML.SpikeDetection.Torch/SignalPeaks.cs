using TorchSharp;
using static TorchSharp.torch;
using System.Linq;
using System.Collections.Generic;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents
/// </summary>
public readonly struct SignalPeaks(Tensor mask, List<Tensor> indices)
{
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
