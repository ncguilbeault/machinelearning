using TorchSharp;
using static TorchSharp.torch;
using System.Linq;
using System.Collections.Generic;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents the detected peaks in a signal, including their waveforms, locations, and indices.
/// </summary>
public readonly struct SignalPeaks(Tensor events, List<Tensor> waveforms, List<Tensor> indices) : IEnumerable<(int Sample, int Channel, Tensor Waveform)>
{
    /// <summary>
    /// Gets the size of the window around detected peaks.
    /// </summary>
    public int WindowSize => (int)Waveforms.FirstOrDefault().size(2);

    /// <summary>
    /// Gets the number of channels in the input signal.
    /// </summary>
    public int NumChannels => Waveforms.Count;

    /// <summary>
    /// Gets the number of channels represented in the waveforms.
    /// </summary>
    public int NumWaveformChannels => (int)Waveforms.FirstOrDefault().size(1);

    /// <summary>
    /// Gets a mask tensor indicating the locations of detected peaks in the signal, where non-zero values correspond to detected peaks and has shape (numSamples, numChannels).
    /// </summary>
    public Tensor Events => events;

    /// <summary>
    /// Gets a list of tensors containing the waveforms of detected peaks in the signal, where each tensor corresponds to detected peaks on each channel and has shape (numPeaks, numWaveformChannels, numSamplesPerPeak).
    /// </summary>
    public List<Tensor> Waveforms => waveforms;

    /// <summary>
    /// Gets a list of tensors containing the indices of detected peaks for each channel in the signal. The tensor for channel i has shape (numPeaks).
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

    /// <inheritdoc/>
    public IEnumerator<(int Sample, int Channel, Tensor Waveform)> GetEnumerator()
    {
        for (int i = 0; i < waveforms.Count; i++)
        {
            for (int j = 0; j < indices[i].size(0); j++)
            {
                var sample = indices[i][j].to(ScalarType.Int32).item<int>();
                var channel = i;
                var waveform = waveforms[i][j].view(1, NumWaveformChannels, WindowSize);
                yield return (sample, channel, waveform);
            }
        }
    }

    /// <inheritdoc/>
    System.Collections.IEnumerator System.Collections.IEnumerable.GetEnumerator()
    {
        return GetEnumerator();
    }
}
