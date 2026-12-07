# Weather classification from images

An interactive Colab notebook that presents two things: a Keras CNN that sorts sky photos into four weather classes, and an unsupervised view of the same images using PCA and fuzzy c-means.

`WeatherClassification_Presentation.ipynb` is the presentation notebook. It loads a model that was already trained and makes the results explorable through widgets. The training code is not in this repo.

## Question

Can a model tell **Cloudy, Rain, Shine and Sunrise** apart from a single photo? And without labels, do the images form natural groups that match those classes?

## Data

The data is the [Multi-class Images for Weather Classification](https://www.kaggle.com/datasets/somesh24/multiclass-images-for-weather-classification) dataset on Kaggle (`dataset2`). It mirrors the *Multi-class Weather Dataset for Image Classification* by G. Ajayi, published on Mendeley Data in 2018 under CC BY 4.0.

- The notebook works with 1,120 RGB images, resized to 224×224×3 and stored as NumPy arrays (`imgs.npy`, `labels.npy`)
- 4 classes: Cloudy, Rain, Shine, Sunrise

## Approach

**Supervised classification**
- A Keras CNN is loaded from `final_comp_relurelu.h5`, which was trained in a separate notebook
- 75/25 train/test split (`random_state=42`)
- An `ipywidgets` slider steps through the 280 test images. For each image it shows the predicted probability of every class next to a weather icon.
- `probs_plotter_outer()` classifies any image from a URL or a local path. The notebook demos it on a photo downloaded from the web.
- A `comparison()` helper reports test accuracy and a confusion matrix normalised by predicted class. Its call is commented out, so no metrics are saved in the notebook.

**Unsupervised exploration**
- Flatten each image to 150,528 values and apply PCA that keeps 90% of the variance, which gives 76 components on the 1,008-image training split
- Run fuzzy c-means (`fuzzy-c-means` package). A slider sets the number of clusters (2–15), and the clusters are plotted on the first two principal components.
- An image-scatter view places sampled thumbnails at their PCA coordinates, so you can see what each region of the space looks like

## Run it

The notebook was written for Google Colab and reads its inputs from Google Drive. None of these files are in the repo:

```
/content/drive/MyDrive/Colab Notebooks/Weather-Arrays/imgs.npy
/content/drive/MyDrive/Colab Notebooks/Weather-Arrays/labels.npy
/content/drive/MyDrive/Colab Notebooks/Weather-Arrays/final_comp_relurelu.h5
/content/drive/MyDrive/Colab Notebooks/WeatherIcons/{Cloudy,Rainy,Sunny,...}Icon.png
```

To run it, open the notebook in Colab and uncomment the `drive.mount` cell. Then put the arrays (224×224 resizes of the Kaggle images), a trained model and the icon PNGs at those paths.

## Stack

Python, TensorFlow/Keras, scikit-learn (PCA, train/test split), fuzzy-c-means, OpenCV, ipywidgets, matplotlib/seaborn, Google Colab

## What I'd do next

- Commit the preprocessing and training notebook, and report test accuracy and a confusion matrix in this README
- Replace the hard-coded Drive paths with relative paths and a download script, so the repo runs from a fresh clone
- Score the fuzzy clusters against the true labels (e.g. adjusted Rand index), and try clustering on CNN or pretrained embeddings instead of raw pixels
