using System;
using System.IO;
using System.ComponentModel;
using System.Reactive.Linq;
using TorchSharp;
using static TorchSharp.torch;

namespace Bonsai.ML.Torch
{
    /// <summary>
    /// Saves the input tensor to the specified file.
    /// </summary>
    [Combinator]
    [Description("Saves the input tensor to the specified file.")]
    [WorkflowElementCategory(ElementCategory.Sink)]
    public class SaveTensor
    {
        /// <summary>
        /// The path to the file where the tensor will be saved.
        /// </summary>
        [FileNameFilter("Binary files(*.bin)|*.bin|Tensor files(*.pt)|*.pt|All files|*.*")]
        [Editor("Bonsai.Design.SaveFileNameEditor, Bonsai.Design", DesignTypes.UITypeEditor)]
        [Description("The path to the file where the tensor will be saved.")]
        public string FilePath { get; set; } = string.Empty;

        public Suffix FileSuffix { get; set; } = Suffix.None;

        private int GetFileCount(string directory, string basename, string extension)
        {
            var count = 0;
            string newPath = Path.Combine(directory, $"{basename}_{count}{extension}");
            while (File.Exists(newPath))
            {
                count++;
                newPath = Path.Combine(directory, $"{basename}_{count}{extension}");
            }
            return count;
        }

        /// <summary>
        /// Saves the input tensor to the specified file.
        /// </summary>
        /// <param name="source"></param>
        /// <returns></returns>
        public IObservable<Tensor> Process(IObservable<Tensor> source)
        {
            return source.Do(tensor =>
            {
                var path = FilePath;

                var extension = Path.GetExtension(path);
                var filename = Path.GetFileNameWithoutExtension(path);
                var directory = Path.GetDirectoryName(path);

                var suffix = FileSuffix switch
                {
                    Suffix.FileCount => $"_{GetFileCount(directory, filename, extension)}",
                    Suffix.Timestamp => $"_{DateTime.Now:yyyy-MM-dd_HH-mm-ss.fffffff}",
                    _ => string.Empty
                };

                tensor.Save(Path.Combine(directory, $"{filename}{suffix}{extension}"));
            });
        }
    }

    public enum Suffix
    {
        None,
        FileCount,
        Timestamp
    }
}
