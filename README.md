# Image-Identification-Using-Deep-Learning

## Project Topic

This is the dataset I am using for my deep learning project: 

https://www.kaggle.com/datasets/alessiocorrado99/animals10/data

I like this dataset because it has simple categories, and a large number of images (28,000). The categories are: dog, horse, elephant, butterfly, chicken, cat, cow, spider, sheep, and squirrel. This is a set of images that someone used for their matriculation thesis, and it has been downloaded from Kaggle over 100,000 times, so I believe it is a good test dataset to use. These are all images that have been collected from Google Images.

For this project, I will test a Convolutional Neural Network (CNN), and adjust the hyperparameters to see how it affects my model's performance. I wanted to keep this project simple, so my main goal is to get the best-working model I can. 

## Data cleaning and EDA, Data Preprocessing 

The first issue I noticed is that my folder names are all in Italian. So I needed to rename each folder with the corresponding English name. 

To check my class distribution, to see if my dataset is imbalanced. I can see that some groups, like dogs, have three times the amount of images as other groups, like elephants. But even in the elephant group, there are approximately 1500 images, so that should still be enough to make a working model. If I have issues later on with the groups with less images, I will come back to this. 

<img src="Images/image_distribution.png" width="500">

To check the dimensions of my images, to see how much they vary, because they were collected from google images. Because my dog folder has the most images, I took the dimensions of all the images in that folder. I can see that there is a wide variety of image sizes I will either need to crop or resize my images. I will try both options when I start working with my model. 

<img src="Images/image_size_distribution.png" width="500">

To get a quick overview of my images, I selected a random image from each folder. From this, I could see that there are a wide variety of images, some where the animal is in the center, some where the animal is more to the side. Some with a single animal, and some with multiple. Some have a watermark or frame, while others don't. My guess is that resizing my images will be better than cropping for this dataset, because there is so much variety, but I will try both and see. 

<img src="Images/image_snippet.png" width="700">

Next, I checked to see if there were any corrupt images using .verify() and did not see any corrupt images. This function will not detect all corrupt images as it doesn't actually open every image, but this is a quick way to initially check for corrupt images. 

Next, I collected all of the color formats that the images have, and counted how many images are of each type. It told me that I have 26,128 RGB images, 49 RGBA images, 1 CMYK image, and 1 L image. Because so many images are RGB, I decided to delete the images that are not RGB. 

All images were resized to 128 x 128 by stretching or squashing the images, not by cropping. The original files have not been edited so I can go back and change this later if needed. I resized the images to make the input dimensions consistent, and make the training faster, as most of the images will contain fewer pixels than they did before. I also kept the original image proportions.

All images were changed from their 0-255 RGB scale to a 0-1 scale to help the model work faster and more efficiently. 

The images were divided into test and training sets, with 20% of the images used for training, and 80% of the images used for testing. I stratified the data so there was an even amount of images in the test and training sets for each image category. 

The category names were one hot encoded, to change their names from words to numeric, because the model needs a numeric way to represent each category. 


## First Model - Simple CNN

For this project, I wanted to start with a simple CNN to get a baseline model to work with. I wanted to use a more generic model, so I followed this tutorial: https://www.geeksforgeeks.org/machine-learning/image-classifier-using-cnn/

<img src="Images/Simple_CNN_Initial_Summary.png" width="500">

From looking at the initial summary, and the initial accuracy, the first major problem I can see is overfitting. While the training data builds a more accurate model as the number of epochs increases, that doesn't help increase the test data accuracy to much more than 60%. I can further see this because one layer contains over 4 million parameters, which was created because the layer before, the flatten layer, turns the feature map into a vector of 65,000 parameters. 

## Simple CNN Hyperparameter Tuning

The first issue I wanted to fix is that flatten was creating too many parameters in my model. So I replaced the flatten step with GlobalMaxPooling2D. This decreased the number of parameters at that step from 4 million to 4 thousand. This made the test and training accuracy much closer to each other, and improved the test accuracy. 

<img src="Images/Simple_CNN_test_2.png" width="500">

One alternative to Global Max Pooling is Global Average Pooling. Global max pooling takes the strongest activation feature from each image, but global average pooling takes the activations from the entire image. This model did not perform as well, so I will stick with global max pooling.

<img src="Images/Simple_CNN_test_3.png" width="500">

To help with the variety of images, I added an image augmentation step to my model. All of the images in my model were selected from google images, and have a variety of sizes, number of animals, orientations, etc. This helps with the wide variety of images. I also tested this model with 30 epochs, because it looked like 15 epochs was not enough for this specific model. I can see that the model improves slightly with the addition of image augmentation, so I will keep this aspect in the model. 

<img src="Images/Simple_CNN_test_4.png" width="500">

Next, I wanted to test what adding another convolution layer to the model would do. It increased the number of parameters but also increased the model's peformance slightly

<img src="Images/Simple_CNN_test_5.png" width="500">

I increased the number of filters, which allows the model to detect more complex patterns. This slightly increased the model's peformance.

<img src="Images/Simple_CNN_test_6.png" width="500">

I added a dropout layer to the model, which disabled a portion of the neurons during training. This helped reduce the overfitting issue. 

<img src="Images/Simple_CNN_test_7.png" width="500">

After repeatedly tuning this model, I was able to improve the training and test accuracy from 55% to 70%, and decreased the overfitting issue. There are more ways to improve this model, at this point I wanted to see if there was a better CNN model that could be used for this dataset. 

## Second Model - MobileNetV2 Pretrained Model

The second model I wanted to try was a pretrained model. I tried MobileNetV2 because it is known for being lightweight (uses fewer parameters) so it can run faster. It was also already trained on 1,000 different object types, so I thought it would work well for my images because the animals in my model are very common animals.  This model worked much better than the simple CNN. The main change I noticed is that there was overfitting, so I decided to decrease the number of epochs for future tests. 

https://www.tensorflow.org/tutorials/images/transfer_learning

<img src="Images/MobileNetV2_test_1.png" width="500">

## MobileNetV2 Hyperparameter Tuning

I struggled to improve this model because it was already working so well. I tried similar methods to what I changed in my simple CNN, and while I could decrease overfitting, I couldn't improve the test accuracy. After researching my model, I learned that it was originally trained on 224x224 images, so I re-uploaded my images and changed them from 128x128 to 224x224, and that increased the test accuracy from 92% to 95%.

<img src="Images/MobileNetV2_test_1.png" width="500">


## Third Model - EfficientNetB0 Pretrained Model

Another model I wanted to try was the EfficientNetB0 pretrained model. I liked this one because the setup was almost exactly the same as the previous model. It also has a high accuracy without major memory or computational demands. This model had the highest accuracy so far in the test data, so I decided not to tune the hyperparameters. 

<img src="Images/EfficientNetB0_test_1.png" width="500">

## Discussion and Conclusion

In this project, I tested three different CNN models to try and categorize images of animals into 10 different categories. The pretrained models worked much better than my initial Simple CNN, but I'm sure with more hyperparameter tuning I could have continued to improve the model. 

So far, I have only judged how well each model worked by looking at the model's accuracy. I wanted to further compare each model by looking at the loss, the precision, recall, F1 score, and to make a confusion matrix. 

<p align="center">
  <img src="Images/SimpleCNN_accuracy.png" width="45%">
  <img src="Images/SimpleCNN_loss.png" width="45%">
</p>

<p align="center">
  <img src="Images/SimpleCNN_metrics.png" width="45%">
  <img src="Images/SimpleCNN_confusion.png" width="45%">
</p>

For my simple CNN, looking at my confusion matrix, I find it interesting that my model seems to have been the worst at categorizing dogs. It looks like dogs were frequently predicted to be every other animal type. Some of the biggest mistakes were that dogs were categorized as chickens, and that squirrels were categorized as spiders. I would have to look at those specific images to be sure, but I wonder if things in the background of the image, rather than the animal itself, could explain why they were frequently mis-categorized. Squirrels and spiders are both in trees, so that could explain why those images weren't categorized correctly.

<p align="center">
  <img src="Images/MobileNetV2_accuracy.png" width="45%">
  <img src="Images/MobileNetV2_loss.png" width="45%">
</p>

<p align="center">
  <img src="Images/MobileNetV2_metrics.png" width="45%">
  <img src="Images/MobileNetV2_confusion.png" width="45%">
</p>

MobileNetV2 had a huge improvement over my simple CNN. It still showed some signs of overfitting, but had much higher accuracy than the previous model. There were still a few commonly mis-categorized animals, which were horses and sheep being categorized as cows. This would make sense because they are all farm animals, and likely were in the same environment. 

<p align="center">
  <img src="Images/EfficientNetB0_accuracy.png" width="45%">
  <img src="Images/EfficientNetB0_loss.png" width="45%">
</p>

<p align="center">
  <img src="Images/EfficientNetB0_metrics.png" width="45%">
  <img src="Images/EfficientNetB0_confusion.png" width="45%">
</p>

This model worked the best, as it had the highest accuracy, low loss, and few animals that were mis-categorized. The only major difference I can see is that this model had a harder time categorizing cows than the MobileNetV2 model. 

In the future, I'd like to continue to tune my simple CNN, to see what exactly my model needs to work as well as the pretrained models. I'd like to spend more time investigating the miscategorized images, to try and determine what issues my model has. 




