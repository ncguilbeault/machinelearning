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
    private record struct PeakRef(int Sample, int Channel, int RowIndex, double Value);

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
            var wfTensor = peaks.Waveforms[ch];

            int n = (int)idxTensor.size(0);
            var list = new List<PeakRef>(n);

            for (int row = 0; row < n; row++)
            {
                int sample = idxTensor[row].to(ScalarType.Int32).item<int>();
                var waveform = wfTensor[row];

                double value = waveform.min().to(ScalarType.Float64).item<double>();
                var pr = new PeakRef(sample, ch, row, value);

                list.Add(pr);
                peakId[new PeakKey(sample, ch)] = pr;
            }

            list.Sort((a, b) => a.Sample.CompareTo(b.Sample));
            byCh[ch] = list;
        }

        int tw = (int)Math.Round(temporalWindowSeconds * fs);

        var visited = new HashSet<PeakKey>();
        var chosen = new List<PeakRef>();

        foreach (var kv in byCh)
        {
            foreach (var p0 in kv.Value)
            {
                var key0 = new PeakKey(p0.Sample, p0.Channel);
                if (visited.Contains(key0))
                    continue;

                var q = new Queue<PeakKey>();
                var cluster = new List<PeakRef>();

                visited.Add(key0);
                q.Enqueue(key0);

                while (q.Count > 0)
                {
                    var k = q.Dequeue();
                    if (!peakId.TryGetValue(k, out var pr))
                        continue;

                    cluster.Add(pr);

                    var candidateChannels = neighbors[pr.Channel].to(ScalarType.Int32).data<int>().ToArray();

                    foreach (int c2 in candidateChannels)
                    {
                        if (c2 < 0 || c2 >= peaks.NumChannels) continue;
                        if (!byCh.TryGetValue(c2, out var lst) || lst.Count == 0)
                            continue;

                        int s = pr.Sample;
                        int lo = s - tw;
                        int hi = s + tw;

                        int start = LowerBoundBySample(lst, lo);
                        for (int i = start; i < lst.Count; i++)
                        {
                            var cand = lst[i];
                            if (cand.Sample > hi)
                                break;

                            var k2 = new PeakKey(cand.Sample, cand.Channel);
                            if (peakId.ContainsKey(k2) && !visited.Contains(k2))
                            {
                                visited.Add(k2);
                                q.Enqueue(k2);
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
        int lo = 0, hi = list.Count;
        while (lo < hi)
        {
            int mid = lo + ((hi - lo) / 2);
            if (list[mid].Sample < target) lo = mid + 1;
            else hi = mid;
        }
        return lo;
    }

    private static SignalPeaks BuildSubsetSignalPeaks(SignalPeaks original, List<PeakRef> chosen, List<Tensor> neighborChannels, List<Tensor> neighborsValid)
    {
        var chosenByCh = new List<List<int>>(original.NumChannels);
        for (int ch = 0; ch < original.NumChannels; ch++)
            chosenByCh.Add(new List<int>());

        foreach (var p in chosen)
            chosenByCh[p.Channel].Add(p.RowIndex);

        var newIndices = new List<Tensor>(original.NumChannels);
        var newWaveforms = new List<Tensor>(original.NumChannels);

        for (int ch = 0; ch < original.NumChannels; ch++)
        {
            var rows = chosenByCh[ch];
            rows.Sort();

            if (rows.Count == 0)
            {
                var emptyIdx = empty([0], dtype: original.Indices[ch].dtype, device: original.Indices[ch].device);
                var emptyWf = empty(
                    [0, neighborChannels[ch].size(0), original.Waveforms[ch].size(2)],
                    dtype: original.Waveforms[ch].dtype,
                    device: original.Waveforms[ch].device);

                newIndices.Add(emptyIdx);
                newWaveforms.Add(emptyWf);
                continue;
            }

            var idx = tensor(rows, dtype: ScalarType.Int64, device: original.Indices[ch].device);

            var subIdx = original.Indices[ch].index_select(0, idx);

            var subWf = zeros([idx.size(0), neighborChannels[ch].size(0), original.Waveforms[ch].size(2)],
                dtype: original.Waveforms[ch].dtype, device: original.Waveforms[ch].device);

            for (var i = 0; i < idx.size(0); i++)
            {
                for (var j = 0; j < neighborChannels[ch].size(0); j++)
                {
                    if (neighborsValid[ch][j].item<bool>())
                    {
                        var neighborCh = neighborChannels[ch][j].item<int>();
                        var neighborWaveform = original.Waveforms[neighborCh].index_select(0, idx);
                        subWf[i, j] = neighborWaveform[i];
                    }
                }
            }

            newIndices.Add(subIdx);
            newWaveforms.Add(subWf);
        }

        var numSamples = original.Events.size(0);
        var numChannels = original.Events.size(1);

        var newEvents = zeros([numSamples, numChannels],
                                    dtype: original.Events.dtype,
                                    device: original.Events.device);

        foreach (var p in chosen)
        {
            newEvents[p.Sample, p.Channel] = ones([], dtype: original.Events.dtype, device: original.Events.device);
        }

        return new SignalPeaks(original.WindowSize, original.NumChannels, newEvents, newWaveforms, newIndices);
    }
}
