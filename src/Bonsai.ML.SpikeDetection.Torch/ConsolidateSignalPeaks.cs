using System;
using System.Linq;
using System.Reactive.Linq;
using System.Collections.Generic;
using System.ComponentModel;
using static TorchSharp.torch;

namespace Bonsai.ML.SpikeDetection.Torch;

/// <summary>
/// Represents an operator that consolidates detected peaks across channels based on spatiotemporal peak proximity.
/// </summary>
[Combinator]
[WorkflowElementCategory(ElementCategory.Transform)]
[Description("Consolidates detected peaks across channels based on spatiotemporal peak proximity.")]
public class ConsolidateSignalPeaks
{
    /// <summary>
    /// Gets or sets the sampling frequency of the input signal in Hz, which is used to convert the temporal window from seconds to samples.
    /// </summary>
    [Description("The sampling frequency of the input signal in Hz, which is used to convert the temporal window from seconds to samples.")]
    public float Frequency { get; set; }

    /// <summary>
    /// Gets or sets the temporal window in seconds for consolidating peaks across channels.
    /// </summary>
    [Description("The temporal window in seconds for consolidating peaks across channels.")]
    public float TimeWindow { get; set; }

    /// <summary>
    /// Gets or sets the minimum number of channels that must have a peak within the temporal window for a cluster of peaks to be retained.
    /// </summary>
    [Description("The minimum number of channels that must have a peak within the temporal window for a cluster of peaks to be retained.")]
    public int? MinimumChannels { get; set; }

    /// <summary>
    /// Consolidates signal peaks across channels by selecting a subset of the original peaks that represent the strongest peak within a cluster of peaks occurring within the specified spatiotemporal window.
    /// </summary>
    /// <param name="source"></param>
    /// <returns></returns>
    public IObservable<SignalPeaks> Process(IObservable<Tuple<SignalPeaks, List<Tensor>>> source)
    {
        return source.Select(tuple =>
        {
            var peaks = tuple.Item1;
            var neighbors = tuple.Item2;
            var chosenPeaks = Consolidate(peaks, Frequency, neighbors, TimeWindow, MinimumChannels);
            return BuildSubsetSignalPeaks(peaks, chosenPeaks, neighbors, neighbors.Select(n => ones_like(n, dtype: ScalarType.Bool)).ToList());
        });
    }

    public IObservable<SignalPeaks> Process(IObservable<Tuple<SignalPeaks, Tuple<List<Tensor>, List<Tensor>>>> source)
    {
        return source.Select(tuple =>
        {
            var peaks = tuple.Item1;
            var neighbors = tuple.Item2.Item1;
            var neighborsValid = tuple.Item2.Item2;
            var chosenPeaks = Consolidate(peaks, Frequency, neighbors, TimeWindow, MinimumChannels);
            return BuildSubsetSignalPeaks(peaks, chosenPeaks, neighbors, neighborsValid);
        });
    }

    private record struct PeakKey(int Sample, int Channel);
    private record struct PeakRef(int Sample, int Channel, int Count, double Value);

    private static List<PeakRef> Consolidate(
        SignalPeaks peaks,
        double fs,
        List<Tensor> neighbors,
        double temporalWindowSeconds,
        int? minChannels = null)
    {
        var byCh = new Dictionary<int, List<PeakRef>>(peaks.NumChannels);
        var peakId = new Dictionary<PeakKey, PeakRef>();

        for (int ch = 0; ch < peaks.NumChannels; ch++)
        {
            var idxTensor = peaks.Indices[ch];
            var waveformTensor = peaks.Waveforms[ch];

            int numWaveforms = (int)idxTensor.size(0);
            var list = new List<PeakRef>(numWaveforms);

            for (int i = 0; i < numWaveforms; i++)
            {
                int sample = idxTensor[i].to(ScalarType.Int32).item<int>();
                var waveform = waveformTensor[i, ch];

                double value = waveform.min().to(ScalarType.Float64).item<double>();
                var peakRef = new PeakRef(sample, ch, i, value);

                list.Add(peakRef);
                peakId[new PeakKey(sample, ch)] = peakRef;
            }

            list.Sort((a, b) => a.Sample.CompareTo(b.Sample));
            byCh[ch] = list;
        }

        int timeWindow = (int)Math.Round(temporalWindowSeconds * fs);

        var visited = new HashSet<PeakKey>();
        var chosen = new List<PeakRef>();

        foreach (var kv in byCh)
        {
            foreach (var peak0 in kv.Value)
            {
                var key0 = new PeakKey(peak0.Sample, peak0.Channel);
                if (visited.Contains(key0))
                    continue;

                var q = new Queue<PeakKey>();
                var cluster = new List<PeakRef>();

                visited.Add(key0);
                q.Enqueue(key0);

                while (q.Count > 0)
                {
                    var keyNew = q.Dequeue();
                    if (!peakId.TryGetValue(keyNew, out var peakRef))
                        continue;

                    cluster.Add(peakRef);

                    var candidateChannels = neighbors[peakRef.Channel].to(ScalarType.Int32).data<int>().ToArray();

                    foreach (int ch2 in candidateChannels)
                    {
                        if (ch2 < 0 || ch2 >= peaks.NumChannels) continue;
                        if (!byCh.TryGetValue(ch2, out var peakRefList) || peakRefList.Count == 0)
                            continue;

                        int sample = peakRef.Sample;
                        int lowRange = sample - timeWindow;
                        int highRange = sample + timeWindow;

                        int start = LowerBoundBySample(peakRefList, lowRange);
                        for (int i = start; i < peakRefList.Count; i++)
                        {
                            var candidate = peakRefList[i];
                            if (candidate.Sample > highRange)
                                break;

                            var key2 = new PeakKey(candidate.Sample, candidate.Channel);
                            if (peakId.ContainsKey(key2) && !visited.Contains(key2))
                            {
                                visited.Add(key2);
                                q.Enqueue(key2);
                            }
                        }
                    }
                }

                if (minChannels.HasValue && cluster.Select(x => x.Channel).Distinct().Count() < minChannels.Value)
                    continue;

                var best = cluster[0];
                for (int i = 1; i < cluster.Count; i++)
                    if (cluster[i].Value < best.Value)
                        best = cluster[i];

                chosen.Add(best);
            }
        }

        return chosen;
    }

    private static int LowerBoundBySample(List<PeakRef> list, int target)
    {
        var low = 0;
        var high = list.Count;
        while (low < high)
        {
            int mid = low + ((high - low) / 2);
            if (list[mid].Sample < target) low = mid + 1;
            else high = mid;
        }
        return low;
    }

    private static SignalPeaks BuildSubsetSignalPeaks(SignalPeaks original, List<PeakRef> chosen, List<Tensor> neighborChannels, List<Tensor> neighborsValid)
    {
        var idxType = original.Indices[0].dtype;
        var waveformType = original.Waveforms[0].dtype;
        var eventType = original.Events.dtype;
        var device = original.Events.device;

        var waveformSize = original.Waveforms[0].size(2);

        var chosenByCh = new List<List<int>>(original.NumChannels);
        for (int ch = 0; ch < original.NumChannels; ch++)
            chosenByCh.Add(new List<int>());

        foreach (var p in chosen)
            chosenByCh[p.Channel].Add(p.Count);

        var newIndices = new List<Tensor>(original.NumChannels);
        var newWaveforms = new List<Tensor>(original.NumChannels);

        for (int ch = 0; ch < original.NumChannels; ch++)
        {
            var waveformCounts = chosenByCh[ch];
            waveformCounts.Sort();
            var waveformCount = waveformCounts.Count;
            var neighborsCount = neighborChannels[ch].size(0);

            if (waveformCount == 0)
            {
                var emptyIdx = empty([0], dtype: idxType, device: device);
                var emptyWaveform = empty(
                    [0, neighborsCount, waveformSize + 1],
                    dtype: waveformType,
                    device: device);

                newIndices.Add(emptyIdx);
                newWaveforms.Add(emptyWaveform);
                continue;
            }

            var waveformIdx = tensor(waveformCounts, dtype: ScalarType.Int64, device: device);

            var newIdx = original.Indices[ch].index_select(0, waveformIdx);

            var newWaveform = zeros([waveformCount, neighborsCount, waveformSize + 1],
                dtype: waveformType, device: device);

            for (var i = 0; i < waveformCount; i++)
            {
                for (var j = 0; j < neighborsCount; j++)
                {
                    var neighborCh = neighborChannels[ch][j];
                    var channelWaveforms = original.Waveforms[ch];
                    if (neighborCh.item<long>() >= original.NumChannels)
                        continue;
                    var neighborWaveform = channelWaveforms[waveformIdx[i], neighborCh];
                    newWaveform[i, j, TensorIndex.Slice(0, waveformSize)] = neighborWaveform;
                    newWaveform[i, j, -1] = neighborsValid[ch][j];
                }
            }

            newIndices.Add(newIdx);
            newWaveforms.Add(newWaveform);
        }

        var numSamples = original.Events.size(0);
        var numChannels = original.Events.size(1);

        var newEvents = zeros([numSamples, numChannels], dtype: eventType, device: device);

        foreach (var p in chosen)
        {
            newEvents[p.Sample, p.Channel] = ones([], dtype: eventType, device: device);
        }

        return new SignalPeaks(newEvents, newWaveforms, newIndices);
    }
}
