# DeepSeek V4.1 graph demo assets

The `deepseek-v41-flash/config.json` and `tokenizer.json` files are unchanged
copies of the [DeepSeek-V4.1-Flash release][deepseek] by DeepSeek under the
[MIT license](deepseek-v41-flash/LICENSE). The accompanying
`tokenizer_config.json` supplies local fast-tokenizer settings for the
text-only demo. At launch the script creates a copy of the model configuration
with a smaller Engram dimension.

The bundled `wikitext-2-raw-train.parquet` is the unmodified WikiText-2
Raw v1 training split. WikiText was assembled by Stephen Merity, Caiming Xiong,
James Bradbury, and Richard Socher from articles written by Wikipedia
contributors. See the [dataset card][wikitext] and the
[original training file][train]. The dataset card lists
[CC BY-SA 3.0][cc] and [GFDL][gfdl]. The launcher derives local JSONL by
dropping empty or whitespace-only rows, keeping the original text and order.

[deepseek]: https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/314113f8a7dadb388215396ba5fbee2c610a04d6
[wikitext]: https://huggingface.co/datasets/Salesforce/wikitext
[train]: https://huggingface.co/datasets/Salesforce/wikitext/blob/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet
[cc]: https://creativecommons.org/licenses/by-sa/3.0/
[gfdl]: https://www.gnu.org/licenses/fdl-1.3.html
