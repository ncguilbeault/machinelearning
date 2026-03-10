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

    /// <summary>
    /// Constructs spatial neighbor relationships between recording sites based on the probe geometry.
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    /// <exception cref="InvalidOperationException"></exception>
    public IObservable<List<Tensor>> Process(IObservable<Tensor> source)
    {
        return source.Select(coordinates =>
        {
            using var _ = NewDisposeScope();

            var radius = Radius;
            var includeSelf = IncludeSelf;
            var numNeighbors = NumNeighbors;
            var device = coordinates.device;
            var numCoordinates = coordinates.size(0);

            var distances = cdist(coordinates, coordinates);
            if (!includeSelf)
                distances += eye(numCoordinates, device: device) * float.PositiveInfinity;

            var withinRadius = ones_like(distances, dtype: ScalarType.Bool);
            if (radius.HasValue)
                withinRadius = distances <= radius;

            if (numNeighbors.HasValue)
            {
                var (_, indices) = topk(distances, numNeighbors.Value, dim: 1, largest: false);
                var mask = zeros_like(withinRadius, device: device);
                mask.scatter_(1, indices, ones_like(indices, device: device, dtype: ScalarType.Bool));
                withinRadius &= mask;
            }

            var channelsWithinRadius = withinRadius.sum(dim: 1, type: ScalarType.Int64);
            var totalCount = channelsWithinRadius.max().item<long>();

            if (totalCount == 0)
                return new List<Tensor>(0);

            var neighbors = new List<Tensor>();
            for (int i = 0; i < numCoordinates; i++)
            {
                if (channelsWithinRadius[i].item<long>() == 0)
                {
                    neighbors.Add(empty([], device: device).MoveToOuterDisposeScope());
                    continue;
                }
                var neighborIndices = where(withinRadius[i])[0];
                var neighborIndicesSorted = neighborIndices[argsort(distances[i][neighborIndices])];
                neighbors.Add(neighborIndicesSorted.MoveToOuterDisposeScope());
            }

            return neighbors;
        });
    }

    public IObservable<Tuple<List<Tensor>, List<Tensor>>> Process(IObservable<Tuple<Tensor, Tensor>> source)
    {
        return source.Select(tuple =>
        {
            var coordinates = tuple.Item1;
            var validChannels = tuple.Item2;

            using var _ = NewDisposeScope();

            var radius = Radius;
            var includeSelf = IncludeSelf;
            var numNeighbors = NumNeighbors;
            var device = coordinates.device;
            var numAllChannels = coordinates.size(0);
            var numRealChannels = (int)validChannels.sum().item<long>();

            var realCoords = coordinates[TensorIndex.Slice(0, numRealChannels)];
            var distances = cdist(realCoords, coordinates);

            if (!includeSelf)
                distances += eye(numRealChannels, numAllChannels, device: device) * float.PositiveInfinity;

            var withinRadius = ones_like(distances, dtype: ScalarType.Bool, device: device);
            if (radius.HasValue)
                withinRadius = distances <= radius.Value;

            if (numNeighbors.HasValue)
            {
                var (_, indices) = topk(distances, numNeighbors.Value, dim: 1, largest: false);
                var mask = zeros_like(withinRadius, device: device);
                mask.scatter_(1, indices, ones_like(indices, device: device, dtype: ScalarType.Bool));
                withinRadius &= mask;
            }

            var channelsWithinRadius = withinRadius.sum(dim: 1, type: ScalarType.Int64).data<long>().ToArray();

            var neighbors = new List<Tensor>(numRealChannels);
            var neighborsValidList = new List<Tensor>(numRealChannels);

            for (int i = 0; i < numRealChannels; i++)
            {
                if (channelsWithinRadius[i] == 0)
                {
                    neighbors.Add(empty([], device: device).MoveToOuterDisposeScope());
                    neighborsValidList.Add(empty([], dtype: ScalarType.Bool, device: device).MoveToOuterDisposeScope());
                    continue;
                }


                var neighborIndices = where(withinRadius[i])[0];
                var neighborIndicesSorted = neighborIndices[argsort(distances[i][neighborIndices])];
                var neighborValid = validChannels[neighborIndicesSorted];

                neighbors.Add(neighborIndicesSorted.MoveToOuterDisposeScope());
                neighborsValidList.Add(neighborValid.MoveToOuterDisposeScope());
            }

            return Tuple.Create(neighbors, neighborsValidList);
        });
    }
}
