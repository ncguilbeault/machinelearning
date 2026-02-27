using TorchSharp;
using static TorchSharp.torch;
using System.Linq;
using System.Collections.Generic;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents the geometry of a probe which including the coordinates of each recording site.
/// </summary>
public readonly struct ProbeGeometry(Tensor coordinates)
{
    /// <summary>
    /// Gets the coordinates of each recording site in the probe geometry.
    /// </summary>
    public readonly Tensor Coordinates => coordinates;

    /// <summary>
    /// Gets the number of recording sites (channels) in the probe geometry, which is determined by the first dimension of the coordinates tensor.
    /// </summary>
    public int NumChannels => (int)coordinates.size(0);

    /// <inheritdoc/>
    public override string ToString()
    {
        return $"ProbeGeometry(Coordinates: {Coordinates.ToString(csharp)})";
    }
}
