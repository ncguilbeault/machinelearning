using TorchSharp;
using static TorchSharp.torch;
using System.Linq;
using System.Collections.Generic;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents the spatial neighborhood relationships between recording sites in a probe geometry.
/// </summary>
public readonly struct ProbeNeighbors(Tensor indices, Tensor valid)
{
    /// <summary>
    /// Gets the neighbor indices for each recording site.
    /// </summary>
    public Tensor Indices => indices;

    /// <summary>
    /// Gets a boolean mask indicating which neighbor indices are valid (i.e., correspond to actual neighbors).
    /// </summary>
    public Tensor Valid => valid;

    /// <inheritdoc/>
    public override string ToString()
    {
        return $"ProbeNeighbors(Indices: {Indices.ToString(csharp)}, Valid: {Valid.ToString(csharp)})";
    }
}
