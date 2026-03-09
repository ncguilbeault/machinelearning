using TorchSharp;
using static TorchSharp.torch;
using System;
using System.Collections.Generic;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents the geometry of a probe which including the coordinates of each recording site.
/// </summary>
public class AugmentedProbeGeometry
{
    private readonly Tensor _augmentedCoordinates;
    private readonly Tensor _validChannels;
    private readonly ProbeGeometry _probeGeometry;

    /// <summary>
    /// Gets the coordinates of the probe geometry.
    /// </summary>
    public ProbeGeometry ProbeGeometry => _probeGeometry;

    /// <summary>
    /// Gets the full augmented coordinates.
    /// </summary>
    public Tensor AugmentedCoordinates => _augmentedCoordinates;

    /// <summary>
    /// Gets the valid channels of the coordinates
    /// </summary>
    public Tensor ValidChannels => _validChannels;

    /// <summary>
    /// Gets the number of channels in the augmented probe geometry.
    /// </summary>
    public int NumAugmentedChannels => (int)_augmentedCoordinates.size(0);

    private Tensor GetCoordSpacing(Tensor coords, int dimension)
    {
        var uniqueCoords = unique(coords[TensorIndex.Colon, dimension]).output;
        return uniqueCoords[-1] - uniqueCoords[0] + (uniqueCoords[1] - uniqueCoords[0]);
    }

    public AugmentedProbeGeometry(ProbeGeometry probeGeometry)
    {
        _probeGeometry = probeGeometry;
        var numChannels = probeGeometry.NumChannels;
        var probeCoordinates = probeGeometry.Coordinates;

        var xSpacing = GetCoordSpacing(probeCoordinates, -2);
        var ySpacing = GetCoordSpacing(probeCoordinates, -1);
        var spacing = stack([xSpacing, ySpacing]);

        var offsetRange = arange(-1, 2, device: probeGeometry.Coordinates.device);
        var cartesianProd = cartesian_prod(offsetRange, offsetRange);
        var cartesianSelection = cartesianProd.any(dim: 1, keepdim: true).squeeze();
        var offsets = cartesianProd[cartesianSelection] * spacing;
        var shifted = probeGeometry.Coordinates.unsqueeze(1) + offsets.unsqueeze(0);

        _augmentedCoordinates = vstack([probeGeometry.Coordinates, shifted.view(-1, probeGeometry.Coordinates.size(1))]);
        _validChannels = zeros(_augmentedCoordinates.size(0), dtype: ScalarType.Bool, device: _augmentedCoordinates.device);
        _validChannels[arange(numChannels)] = true;
    }

    /// <inheritdoc/>
    public override string ToString()
    {
        return $"AugmentedProbeGeometry(Coordinates: {_augmentedCoordinates.ToString(csharp)}, ValidChannels: {ValidChannels.ToString(csharp)})";
    }
}
