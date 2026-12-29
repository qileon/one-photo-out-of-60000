# One photo out of 60,000

I trained the same small network twice. Everything was identical: the starting weights, the order of the photos and every setting. The only difference was one training photo out of 60,000: I replaced it, together with its label, by another one from the same dataset. I wanted to know how many answers would change.

On handwritten digits, 24 of 10,000 test answers changed on average. On photos of clothes it was 229.

Then I made the change smaller. I kept the photo and changed one pixel by 1/255, which is one gray level in these images. The result was almost the same: 23 and 221.

![Changed test answers for every type of change](figures/changed.png)

## Try it

[Open the live demo](https://qileon.github.io/one-photo-out-of-60000/), or open `docs/index.html` in a browser. It trains two small networks on 1,000 digits in the page. Pick a photo, change it and watch the two networks drift apart.

## How it works

Training a network twice usually gives two different networks, because the random numbers and the order of the calculations change. I turned all of that off. As a check, I trained every network a second time with no change. In all 10 cases the two networks were identical to the last bit, and no answer changed.

The network has two convolution layers (16 and 32 filters of size 3x3, each followed by max pooling), a hidden layer with 128 units and an output layer: 206,922 weights in total. I trained it with SGD, a learning rate of 0.02, momentum of 0.9 and batches of 256 photos, for 2,000 steps.

After that I changed one thing at a time:

| Change | Digits (MNIST) | Clothes (Fashion-MNIST) |
| --- | --- | --- |
| Nothing | 0 | 0 |
| One pixel by 1/255 | 23 ± 7 | 221 ± 58 |
| One starting weight, moved to the next number the computer can store (float32) | 22 ± 10 | 174 ± 127 |
| Two photos swap places in the training order | 29 ± 6 | 295 ± 72 |
| One photo replaced by another one | 24 ± 8 | 229 ± 68 |
| One photo gets a wrong label | 26 ± 8 | 236 ± 69 |
| Another random seed | 116 ± 16 | 701 ± 88 |

The numbers are changed answers out of 10,000 test images. Each is the mean and standard deviation of 15 runs (5 networks with 3 different changes each). "Nothing" and "Another random seed" have 5 runs.

## What I found

**A much smaller change gives a similar count.** A new photo, a wrong label and one slightly different pixel change a similar number of answers on average. `compare.py` compares them in pairs on the same five networks:

| Compared to one pixel | Digits: difference (95% interval) | Clothes: difference (95% interval) |
| --- | --- | --- |
| One photo replaced | +1.3 (-4.0 to 6.5) | +7.9 (-13.8 to 29.7) |
| One wrong label | +3.6 (-0.2 to 7.4) | +15.5 (-2.4 to 33.3) |
| One starting weight | -0.8 (-6.7 to 5.1) | -47.3 (-116.5 to 22.0) |
| Two photos swapped | +6.2 (1.9 to 10.5) | +74.4 (37.2 to 111.6) |

An interval that includes zero does not prove that two changes are equal. With five networks, a small difference can stay hidden. Swapping two photos did change more answers than the pixel on both datasets.

They are not all the same answers: a pixel change hits about half of the test images that the replaced photo hits (46% on the digits, 52% on the clothes). So the number of changed answers alone does not show how important a photo is.

**The difference is tiny at first, and then it grows fast.** This is how far apart the weights of the two networks are:

![Distance between the weights of the two networks during training](figures/growth.png)

The distance is measured relative to how far the first network has moved since the start of training. On the digits, the median for one pixel is still below one millionth 50 steps after the photo is used. At step 200 it is 1.6%, compared to 4.0% for a completely different photo, and at step 1,000 the two are close (6% and 8%). This is like the butterfly effect in weather models.

**The accuracy hardly shows it.** On average about as many answers get fixed as broken. Without the runs with another seed, the largest change in accuracy is 0.18 points on the digits and 0.84 on the clothes.

**The answers that change are the unsure ones.** Without the runs with another seed, all changed answers except one had less than 90% confidence. Here are some of them:

![Test images that changed after one photo was replaced](figures/flipped.png)

**Sometimes nothing happens.** In 5 of the 30 runs where I changed one starting weight, the difference stayed tiny (less than one billionth) and no answer changed. I think these weights belong to parts of the network that are not active, but I did not check this.

**Longer training did not remove the effect.** I replaced one photo in networks trained for 250 to 8,000 steps. The mean number of changed answers stayed between 23 and 31 (single runs between 10 and 46), while the accuracy went from 96.3% to 99.0%.

![Changed answers and accuracy by training length](figures/steps.png)

## What is new here and what is not

| Finding | Source |
| --- | --- |
| Changing one weight by the smallest step gives a very different network | Known, [Summers and Dinneen 2021](https://arxiv.org/abs/2103.04514) |
| Training is sensitive to small changes early on | Known, see for example [Kwok et al. 2025](https://arxiv.org/abs/2506.13234) |
| The comparison of one photo, one label, one pixel and one swap with the same networks | My test. I did not find it in the papers I read, but I did not do a full literature review |

## Limits

- One small network type with about 200,000 weights, and small images. Large models can behave differently.
- Training is short: 2,000 steps, which is about 8.5 passes over the data.
- The 15 runs for each change use only 5 different base networks, so they are not fully independent.
- The training length test has 3 runs per point.
- "Identical to the last bit" is true on one computer with the same software. The numbers can be different on other hardware or with other versions.

## Run it

```bash
pip install -r requirements.txt
python prepare_data.py            # downloads about 55 MB into ../data
python -m unittest discover tests # checks on the parts that could fake the result
python run_all.py --seeds 0 1 2 3 4 --pictures 0 1 2   # main experiment, skips results that exist
python run_all.py --sweep --datasets mnist --seeds 0 1 2 --pictures 0
python figures.py                 # figures and docs/results.md
python compare.py                 # each change compared to one pixel
python export_demo.py             # data for the browser demo
node tests/net.test.js            # checks the browser network
```

The results are already in `results/`. The main tables are in [docs/results.md](docs/results.md).

## Files

```text
butterfly/data.py     data, training order and the choice of photos
butterfly/net.py      the network and the settings for identical runs
butterfly/twins.py    the changes and the comparison of two networks
docs/                 browser demo and results table
```

## Data and license

The code is under the MIT license. MNIST is by Y. LeCun, C. Cortes and C. J. C. Burges, and Fashion-MNIST by Zalando Research.
