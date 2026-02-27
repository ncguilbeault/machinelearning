using TorchSharp;
using static TorchSharp.torch;
using System.Linq;
using System.Collections.Generic;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents the spatial neighborhood relationships between recording sites in a probe geometry.
/// </summary>
public readonly struct ProbeNeighbors(int numChannels, Tensor indices, Tensor valid)
{
    /// <summary>
    /// Gets the number of recording sites (channels) in the probe geometry.
    /// </summary>
    public int NumChannels => numChannels;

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

    /// <summary>
    /// Converts ProbeNeighbors tensors (Indices, Valid) into per-channel arrays.
    /// </summary>
    public int[][] ToArrays()
    {
        var indices = Indices.to(ScalarType.Int64);
        var valid = Valid.to(ScalarType.Bool);
        var numChannels = NumChannels;

        int maxNeighbors = (int)indices.size(1);
        var result = new int[numChannels][];

        for (int ch = 0; ch < numChannels; ch++)
        {
            var list = new List<int>(maxNeighbors);
            for (int k = 0; k < maxNeighbors; k++)
            {
                bool isValid = valid[ch, k].item<bool>();
                if (!isValid) continue;

                int nb = (int)indices[ch, k].item<long>();
                if (nb >= 0 && nb < numChannels && nb != ch)
                    list.Add(nb);
            }
            result[ch] = list.ToArray();
        }

        return result;
    }
}
