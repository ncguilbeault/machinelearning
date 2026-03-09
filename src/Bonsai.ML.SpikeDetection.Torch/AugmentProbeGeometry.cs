using System;
using System.Reactive;
using System.Reactive.Linq;
using System.ComponentModel;
using Bonsai.ML.Torch;
using TorchSharp;
using static TorchSharp.torch;
using System.Xml.Serialization;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents an operator that augments a probe geometry by adding additional virtual channels based on the spatial arrangement of the original probe geometry.
/// </summary>
[Combinator]
[Description("Augments a probe geometry by adding additional virtual channels based on the spatial arrangement of the original probe geometry.")]
[WorkflowElementCategory(ElementCategory.Source)]
[TypeConverter(typeof(TensorOperatorConverter))]
public class AugmentProbeGeometry
{
    private Tensor GetCoordSpacing(Tensor coords, int dimension)
    {
        var uniqueCoords = unique(coords[torch.TensorIndex.Colon, dimension]).output;
        return uniqueCoords[-1] - uniqueCoords[0] + (uniqueCoords[1] - uniqueCoords[0]);
    }

    /// <summary>
    /// Generates a sequence of augmented probe geometries.
    /// </summary>
    /// <returns></returns>
    public IObservable<Tuple<Tensor, Tensor>> Process(IObservable<Tensor> source)
    {
        return source.Select(coordinates =>
        {
            using var _ = NewDisposeScope();

            var numChannels = coordinates.size(0);
            var device = coordinates.device;

            var xSpacing = GetCoordSpacing(coordinates, -2);
            var ySpacing = GetCoordSpacing(coordinates, -1);
            var spacing = stack([xSpacing, ySpacing]);

            var offsetRange = arange(-1, 2, device: device);
            var cartesianProd = cartesian_prod(offsetRange, offsetRange);
            var cartesianSelection = cartesianProd.any(dim: 1, keepdim: true).squeeze();
            var offsets = cartesianProd[cartesianSelection] * spacing;
            var shifted = coordinates.unsqueeze(1) + offsets.unsqueeze(0);

            var augmentedCoordinates = vstack([coordinates, shifted.view(-1, coordinates.size(1))]);
            var validChannels = zeros(augmentedCoordinates.size(0), dtype: ScalarType.Bool, device: device);
            validChannels[arange(numChannels)] = true;
            return Tuple.Create(
                augmentedCoordinates.MoveToOuterDisposeScope(), 
                validChannels.MoveToOuterDisposeScope());
        });
    }
}
