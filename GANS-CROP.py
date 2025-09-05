import tensorflow as tf
from tensorflow.keras.layers import (
    Dense,
    LeakyReLU,
    BatchNormalization,
    Reshape,
    Flatten,
    Input,
    Embedding,
    Concatenate,
    Conv2D,
    Conv2DTranspose,
    Dropout,
)
from tensorflow.keras.models import Model
import numpy as np
import os
import cv2
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt

img_shape = (64, 64, 3)
z_dim = 100
num_classes = 11


# Data Augmentation
def load_data(data_dir, img_size=img_shape[:2], crop_size=(56, 56)):
    datagen = ImageDataGenerator(
        rescale=1.0 / 255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        shear_range=0.2,
        zoom_range=0.2,
        horizontal_flip=True,
        fill_mode="nearest",
        preprocessing_function=lambda x: random_crop(x, crop_size),
    )

    image_generator = datagen.flow_from_directory(
        data_dir, target_size=img_size, class_mode="sparse", batch_size=64
    )
    return image_generator


def random_crop(img, crop_size):

    assert img.shape[0] >= crop_size[0]
    assert img.shape[1] >= crop_size[1]
    x = np.random.randint(0, img.shape[1] - crop_size[1])
    y = np.random.randint(0, img.shape[0] - crop_size[0])
    img = img[y : y + crop_size[0], x : x + crop_size[1]]
    img = cv2.resize(img, (img_shape[0], img_shape[1]))

    return img


# Generator
def build_generator(z_dim):
    z = Input(shape=(z_dim,))
    label = Input(shape=(1,))
    label_embedding = Embedding(num_classes, z_dim)(label)
    label_embedding = Flatten()(label_embedding)
    model_input = Concatenate()([z, label_embedding])

    x = Dense(256 * 8 * 8)(model_input)
    x = LeakyReLU(alpha=0.2)(x)
    x = BatchNormalization(momentum=0.8)(x)
    x = Reshape((8, 8, 256))(x)

    x = Conv2DTranspose(128, kernel_size=4, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = BatchNormalization(momentum=0.8)(x)

    x = Conv2DTranspose(64, kernel_size=4, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = BatchNormalization(momentum=0.8)(x)

    x = Conv2DTranspose(32, kernel_size=4, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = BatchNormalization(momentum=0.8)(x)

    x = Conv2DTranspose(3, kernel_size=4, strides=1, padding="same", activation="tanh")(
        x
    )

    model = Model([z, label], x)
    return model


# Build Discriminator Model
def build_discriminator(img_shape):
    img = Input(shape=img_shape)
    label = Input(shape=(1,))

    label_embedding = Embedding(num_classes, np.prod(img_shape))(label)
    label_embedding = Flatten()(label_embedding)

    x = Conv2D(32, kernel_size=4, strides=2, padding="same")(img)
    x = LeakyReLU(alpha=0.2)(x)
    x = Dropout(0.25)(x)

    x = Conv2D(64, kernel_size=4, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = Dropout(0.25)(x)

    x = Conv2D(128, kernel_size=4, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = Dropout(0.25)(x)

    x = Conv2D(256, kernel_size=4, strides=2, padding="same")(x)
    x = LeakyReLU(alpha=0.2)(x)
    x = Dropout(0.25)(x)

    x = Flatten()(x)
    x = Concatenate()([x, label_embedding])

    x = Dense(1, activation="sigmoid")(x)

    model = Model([img, label], x)
    return model


# GAN model
def build_gan(generator, discriminator):
    discriminator.trainable = False
    z = Input(shape=(z_dim,))
    label = Input(shape=(1,))
    img = generator([z, label])
    validity = discriminator([img, label])
    model = Model([z, label], validity)
    model.compile(
        loss="binary_crossentropy", optimizer=tf.keras.optimizers.Adam(0.0002, 0.5)
    )
    return model


data_dir = "./Manga-Faces-dataset"
data_generator = load_data(data_dir)
generator = build_generator(z_dim)
discriminator = build_discriminator(img_shape)
discriminator.compile(
    loss="binary_crossentropy",
    optimizer=tf.keras.optimizers.Adam(0.0002, 0.5),
    metrics=["accuracy"],
)

gan = build_gan(generator, discriminator)

# Training Loop
epochs = 10000
batch_size = 64
half_batch = batch_size // 2

for epoch in range(epochs):
    imgs, labels = next(data_generator)
    valid = np.ones((half_batch, 1))
    fake = np.zeros((half_batch, 1))

    idx = np.random.randint(0, imgs.shape[0], half_batch)
    real_imgs = imgs[idx]
    real_labels = labels[idx]

    z = np.random.normal(0, 1, (half_batch, z_dim))
    gen_labels = np.random.randint(0, num_classes, half_batch)
    fake_imgs = generator.predict([z, gen_labels])

    d_loss_real = discriminator.train_on_batch([real_imgs, real_labels], valid)
    d_loss_fake = discriminator.train_on_batch([fake_imgs, gen_labels], fake)
    d_loss = 0.5 * np.add(d_loss_real, d_loss_fake)

    z = np.random.normal(0, 1, (batch_size, z_dim))
    labels = np.random.randint(0, num_classes, batch_size)
    valid_labels = np.ones((batch_size, 1))

    g_loss = gan.train_on_batch([z, labels], valid_labels)

    if epoch % 100 == 0:
        print(
            f"{epoch} [D loss: {d_loss[0]}, D accuracy: {100*d_loss[1]}] [G loss: {g_loss}]"
        )

    if epoch % 1000 == 0:
        z = np.random.normal(0, 1, (16, z_dim))
        labels = np.random.randint(0, num_classes, 16)
        gen_imgs = generator.predict([z, labels])

        fig, axs = plt.subplots(4, 4)
        count = 0
        for i in range(4):
            for j in range(4):
                axs[i, j].imshow(gen_imgs[count] * 0.5 + 0.5)
                axs[i, j].axis("off")
                count += 1
        os.makedirs("generated_images", exist_ok=True)
        plt.savefig(f"generated_images/epoch_{epoch}.png")
        plt.close()
