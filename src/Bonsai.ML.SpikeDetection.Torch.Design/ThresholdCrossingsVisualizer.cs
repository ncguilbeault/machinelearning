using Bonsai.Design;
using Bonsai.Expressions;
using System;
using System.Collections.Generic;
using System.Reactive;
using System.Reactive.Linq;
using System.ComponentModel;
using System.ComponentModel.Design;
using System.Windows.Forms;
using System.Linq;
using System.Linq.Expressions;
using static TorchSharp.torch;

namespace Bonsai.ML.SpikeDetection.Torch.Design;

public class ThresholdCrossingsVisualizer : MashupVisualizer
{
    private EphysTracesVisualizer _baseVisualizer;

    internal EphysTracesVisualizer BaseVisualizer => _baseVisualizer;

    public override void Load(IServiceProvider provider)
    {
        _baseVisualizer = new EphysTracesVisualizer();
        _baseVisualizer.Load(provider);

        _baseVisualizer.Control.KeyPress += (sender, e) =>
        {
            if (e.KeyChar == ' ')
            {
                _baseVisualizer.PauseUpdate();
                foreach (var mashupSource in MashupSources)
                {
                    if (mashupSource.Visualizer is SignalPeaksOverlay signalPeaksOverlay)
                    {
                        signalPeaksOverlay.PauseUpdate();
                    }
                }
            }
        };

        var visualizerService = (IDialogTypeVisualizerService)provider.GetService(typeof(IDialogTypeVisualizerService));
        visualizerService?.AddControl(_baseVisualizer.Control);

        using var serviceContainer = new ServiceContainer(provider);
        serviceContainer.AddService(typeof(MashupVisualizer), this);
        for (int i = 0; i < MashupSources.Count; i++)
        {
            var source = MashupSources[i];
            if (source.Visualizer is SignalPeaksOverlay signalPeaksOverlay)
            {
                signalPeaksOverlay.ColorIdx = i;
            }
            source.Visualizer.Load(serviceContainer);
        }
        serviceContainer.RemoveService(typeof(MashupVisualizer));
    }

    /// <inheritdoc/>
    public override void Show(object value)
    {
        _baseVisualizer.Show(value);
    }

    /// <inheritdoc/>
    public void ShowBuffer(IList<Timestamped<object>> values)
    {
        _baseVisualizer.ShowBuffer(values);
    }

    private enum SourceType
    {
        Main,
        Mashup
    }

    private record struct ShowAction(SourceType Type, Action<object> Show, object Value);

    /// <inheritdoc/>
    public override IObservable<object> Visualize(IObservable<IObservable<object>> source, IServiceProvider provider)
    {
        if (provider.GetService(typeof(IDialogTypeVisualizerService)) is not Control visualizerControl)
            return source;

        if (MashupSources.Count == 0)
        {
            return Observable.Using(
                () => new Timer(),
                timer =>
                {
                    timer.Interval = 1000 / 60;
                    var timerTick = Observable.FromEventPattern<EventHandler, EventArgs>(
                        handler => timer.Tick += handler,
                        handler => timer.Tick -= handler);
                    timer.Start();
                    var mergedSource = source.SelectMany(xs => xs.ObserveOn(visualizerControl).Do(
                        _ => { },
                        () => visualizerControl.BeginInvoke(SequenceCompleted)));
                    return mergedSource
                        .Timestamp(HighResolutionScheduler.Default)
                        .Buffer(() => timerTick)
                        .Do(ShowBuffer)
                        .Finally(timer.Stop);
                }
            );
        }
        else
        {
            return Observable.Using(
                () => new Timer(),
                timer =>
                {
                    timer.Interval = 1000 / 60;
                    var timerTick = Observable.FromEventPattern<EventHandler, EventArgs>(
                        handler => timer.Tick += handler,
                        handler => timer.Tick -= handler);
                    timer.Start();

                    var mainSource = source.SelectMany(xs =>
                        xs.Select(value => new ShowAction(SourceType.Main, _baseVisualizer.Show, value)));

                    var mashupSources = MashupSources.Select(mashupSource =>
                    {
                        var visualizer = mashupSource.Visualizer;
                        var visualizerSource = mashupSource.Source.Output;
                        return visualizerSource.SelectMany(xs => xs.Select(value => new ShowAction(SourceType.Mashup, visualizer.Show, value)));
                    });

                    return mashupSources
                        .Prepend(mainSource)
                        .Zip()
                        .ObserveOn(visualizerControl)
                        .Timestamp(HighResolutionScheduler.Default)
                        .Buffer(() => timerTick)
                        .Do(buffer =>
                        {
                            var list = (IList<Timestamped<IList<ShowAction>>>)buffer;
                            if (list.Count == 0)
                                return;
                            var timestamp = list[list.Count - 1].Timestamp;
                            var showActions = list[list.Count - 1].Value;
                            object mainValue = null;
                            foreach (var showAction in showActions)
                            {
                                if (showAction.Type == SourceType.Main)
                                {
                                    mainValue = showAction.Value;
                                    showAction.Show(mainValue);
                                }
                                else
                                {
                                    var mashupValue = (mainValue, showAction.Value);
                                    showAction.Show(mashupValue);
                                }
                            }
                        })
                        .Finally(timer.Stop);
                }
            );
        }
    }

    /// <inheritdoc/>
    public override void Unload()
    {
        _baseVisualizer.Unload();
        base.Unload();
    }
}
