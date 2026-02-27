using Bonsai;
using System;
using System.ComponentModel;
using System.Collections.Generic;
using System.Linq;
using System.Reactive.Linq;
using static TorchSharp.torch;
using TorchSharp;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents an operator that constructs a spatial neighborhood mask over the recording sites based on the probe geometry. It can either use a specified radius to determine neighbors or a fixed number of nearest neighbors.
/// </summary>
[Combinator]
[Description("Constructs spatial neighborhood mask over the recording sites based on the probe geometry. It can either use a specified radius to determine neighbors or a fixed number of nearest neighbors.")]
[WorkflowElementCategory(ElementCategory.Transform)]
public class BuildNeighbors
{
    /// <summary>
    /// Gets or sets the radius within which to consider recording sites as neighbors. If not specified, the number of nearest neighbors will be used instead.
    /// </summary>
    [Description("The radius within which to consider recording sites as neighbors. If not specified, the number of nearest neighbors will be used instead.")]
    public double? Radius { get; set; } = 50.0;

    /// <summary>
    /// Gets or sets the maximum number of nearest neighbors to consider for each recording site.
    /// </summary>
    [Description("The maximum number of nearest neighbors to consider for each recording site.")]
    public int? NumNeighbors { get; set; } = null;

    /// <summary>
    /// Gets or sets a value indicating whether to include the recording site itself as a neighbor.
    /// </summary>
    [Description("Indicates whether to include the recording site itself as a neighbor.")]
    public bool IncludeSelf { get; set; } = false;

    private static ProbeNeighbors GetNeighborsIdx(ProbeGeometry probeGeometry, double radius, int? maxNeighbors = null, bool includeSelf = false)
    {
        var mask = GetNeighborMask(probeGeometry, radius, maxNeighbors, includeSelf);
        return BuildProbeNeighbors(mask);
    }

    private static ProbeNeighbors GetNeighborsIdx(ProbeGeometry probeGeometry, int k, bool includeSelf = false)
    {
        var mask = GetNeighborMask(probeGeometry, k, includeSelf);
        return BuildProbeNeighbors(mask);
    }

    private static Tensor GetNeighborMask(ProbeGeometry probeGeometry, double radius, int? maxNeighbors = null, bool includeSelf = false)
    {
        var coords = probeGeometry.Coordinates;
        var distances = cdist(coords, coords);
        var neighborIndices = distances <= radius;

        if (!includeSelf)
        {
            var selfMask = eye(neighborIndices.size(0), dtype: ScalarType.Bool, device: distances.device);
            neighborIndices &= ~selfMask;
        }

        if (maxNeighbors.HasValue)
        {
            var (_, indices) = topk(distances, maxNeighbors.Value + (includeSelf ? 0 : 1), dim: 1, largest: false);
            if (!includeSelf)
            {
                indices = indices[TensorIndex.Ellipsis, TensorIndex.Slice(1)];
            }
            var mask = zeros_like(neighborIndices, device: distances.device);
            mask.scatter_(1, indices, true);
            neighborIndices &= mask;
        }
        return neighborIndices;
    }

    private static Tensor GetNeighborMask(ProbeGeometry probeGeometry, int k, bool includeSelf = false)
    {
        var coords = probeGeometry.Coordinates;
        var distances = cdist(coords, coords);
        var (_, indices) = topk(distances, k + (includeSelf ? 1 : 0), dim: 1, largest: false);
        if (!includeSelf)
        {
            indices = indices[TensorIndex.Ellipsis, TensorIndex.Slice(1)];
        }
        var mask = zeros_like(distances, dtype: ScalarType.Bool, device: distances.device);
        mask.scatter_(1, indices, true);
        return mask;
    }

    private static ProbeNeighbors BuildProbeNeighbors(Tensor neighborMask)
    {
        using var d = NewDisposeScope();

        var C = neighborMask.size(0);
        var device = neighborMask.device;

        var counts = neighborMask.sum(dim: 1, type: ScalarType.Int64);
        var kmax = counts.max().item<long>();

        if (kmax == 0)
        {
            var emptyIdx = empty([C, 0], dtype: ScalarType.Int64, device: device);
            var emptyValid = empty([C, 0], dtype: ScalarType.Bool, device: device);
            return new ProbeNeighbors(
                (int)C,
                emptyIdx.MoveToOuterDisposeScope(),
                emptyValid.MoveToOuterDisposeScope()
            );
        }

        var colIdx = arange(C, dtype: ScalarType.Int64, device: device).unsqueeze(0).expand(C, C);
        var sentinel = full_like(colIdx, C, dtype: ScalarType.Int64);

        var maskedIdx = where(neighborMask, colIdx, sentinel);
        var sortedIdx = sort(maskedIdx, dim: 1).values;

        var neighborsIdx = sortedIdx[TensorIndex.Ellipsis, TensorIndex.Slice(0, kmax)];
        var neighborsValid = neighborsIdx < C;
        neighborsIdx = where(neighborsValid, neighborsIdx, zeros_like(neighborsIdx));

        return new ProbeNeighbors(
            (int)C,
            neighborsIdx.MoveToOuterDisposeScope(),
            neighborsValid.MoveToOuterDisposeScope()
        );
    }

    /// <summary>
    /// Constructs spatial neighbor relationships between recording sites based on the probe geometry.
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    /// <exception cref="InvalidOperationException"></exception>
    public IObservable<ProbeNeighbors> Process(IObservable<ProbeGeometry> source)
    {
        return source.Select(geometry =>
        {
            if (Radius.HasValue)
            {
                return GetNeighborsIdx(geometry, Radius.Value, NumNeighbors, IncludeSelf);
            }
            else if (NumNeighbors.HasValue)
            {
                return GetNeighborsIdx(geometry, NumNeighbors.Value, IncludeSelf);
            }
            else
            {
                throw new InvalidOperationException("Either Radius or NumNeighbors must be specified.");
            }
        });
    }
}
