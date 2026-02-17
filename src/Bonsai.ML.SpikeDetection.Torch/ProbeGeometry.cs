using TorchSharp;
using static TorchSharp.torch;
using System.Linq;
using System.Collections.Generic;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents the geometry of a probe which including the coordinates of each recording site.
/// </summary>
public readonly struct ProbeGeometry
{
    public ProbeGeometry(Tensor coordinates)
    {
        Coordinates = coordinates;
        Distances = cdist(coordinates, coordinates);
    }
    /// <summary>
    /// Gets the coordinates of each recording site in the probe geometry.
    /// </summary>
    public readonly Tensor Coordinates { get; }

    /// <summary>
    /// Gets the pairwise distances between recording sites in the probe geometry.
    /// </summary>
    public readonly Tensor Distances { get; }

    /// <inheritdoc/>
    public override string ToString()
    {
        return $"ProbeGeometry(Coordinates: {Coordinates.ToString(csharp)}, Distances: {Distances.ToString(csharp)})";
    }
}
