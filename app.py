
import streamlit as st
import cv2
import numpy as np
import io
import matplotlib.pyplot as plt

from PIL import Image, ImageEnhance, ImageFilter


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PragyanAI - Image Processing",
    page_icon="🧠",
    layout="wide"
)


# --------------------------------------------------
# APPLICATION TITLE
# --------------------------------------------------

st.title("🧠 PragyanAI")
st.subheader("Python & Computer Vision Lab")

st.write(
    "Upload an image and experiment with different "
    "image processing techniques."
)

st.divider()


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

st.sidebar.header("Image Processing Controls")

uploaded_file = st.sidebar.file_uploader(
    "Upload an Image",
    type=["jpg", "jpeg", "png"]
)

operation = st.sidebar.selectbox(
    "Select Image Processing Operation",
    [
        "Original",
        "Grayscale",
        "Blur",
        "Edge Detection",
        "Sharpening",
        "Brightness",
        "Contrast",
        "Rotation",
        "Resizing",
        "Inversion"
    ]
)


# --------------------------------------------------
# OPERATION PARAMETERS
# --------------------------------------------------

if operation == "Blur":
    blur_value = st.sidebar.slider(
        "Blur Intensity", 1, 25, 5, step=2
    )

elif operation == "Brightness":
    brightness_value = st.sidebar.slider(
        "Brightness", 0.1, 3.0, 1.5
    )

elif operation == "Contrast":
    contrast_value = st.sidebar.slider(
        "Contrast", 0.1, 3.0, 1.5
    )

elif operation == "Rotation":
    rotation_value = st.sidebar.slider(
        "Rotation Angle", 0, 360, 90
    )

elif operation == "Resizing":
    resize_value = st.sidebar.slider(
        "Resize Percentage", 10, 200, 50
    )


# --------------------------------------------------
# IMAGE PROCESSING
# --------------------------------------------------

if uploaded_file is not None:

    try:

        # Read uploaded image
        original_image = Image.open(uploaded_file).convert("RGB")

        processed_image = original_image.copy()

        # ------------------------------------------
        # APPLY SELECTED OPERATION
        # ------------------------------------------

        if operation == "Grayscale":

            processed_image = original_image.convert("L")

        elif operation == "Blur":

            processed_image = original_image.filter(
                ImageFilter.GaussianBlur(
                    radius=blur_value
                )
            )

        elif operation == "Edge Detection":

            image_array = np.array(original_image)

            edges = cv2.Canny(
                image_array,
                100,
                200
            )

            processed_image = Image.fromarray(edges)

        elif operation == "Sharpening":

            processed_image = original_image.filter(
                ImageFilter.SHARPEN
            )

        elif operation == "Brightness":

            enhancer = ImageEnhance.Brightness(
                original_image
            )

            processed_image = enhancer.enhance(
                brightness_value
            )

        elif operation == "Contrast":

            enhancer = ImageEnhance.Contrast(
                original_image
            )

            processed_image = enhancer.enhance(
                contrast_value
            )

        elif operation == "Rotation":

            processed_image = original_image.rotate(
                rotation_value,
                expand=True
            )

        elif operation == "Resizing":

            new_width = int(
                original_image.width * resize_value / 100
            )

            new_height = int(
                original_image.height * resize_value / 100
            )

            processed_image = original_image.resize(
                (new_width, new_height)
            )

        elif operation == "Inversion":

            image_array = np.array(original_image)

            inverted_array = 255 - image_array

            processed_image = Image.fromarray(
                inverted_array
            )


        # ------------------------------------------
        # DISPLAY ORIGINAL AND PROCESSED IMAGES
        # ------------------------------------------

        st.subheader("Image Processing Results")

        col1, col2 = st.columns(2)

        with col1:

            st.markdown("### Original Image")

            st.image(
                original_image,
                use_container_width=True
            )

        with col2:

            st.markdown("### Processed Image")

            st.image(
                processed_image,
                use_container_width=True
            )


        # ------------------------------------------
        # IMAGE INFORMATION
        # ------------------------------------------

        st.divider()

        st.subheader("Image Information")

        info1, info2, info3, info4 = st.columns(4)

        info1.metric(
            "Original Width",
            f"{original_image.width} px"
        )

        info2.metric(
            "Original Height",
            f"{original_image.height} px"
        )

        info3.metric(
            "Processed Width",
            f"{processed_image.width} px"
        )

        info4.metric(
            "Processed Height",
            f"{processed_image.height} px"
        )

        st.write("Selected Operation:", operation)


        # ------------------------------------------
        # 3D IMAGE VISUALIZATION
        # ------------------------------------------

        st.divider()

        st.subheader("3D Image Visualization")

        st.write(
            "Explore the image as a 3D surface based "
            "on its pixel intensity."
        )

        # Convert image into grayscale
        gray_image = processed_image.convert("L")

        # Convert image into NumPy array
        image_array = np.array(gray_image)

        # Reduce image resolution for faster plotting
        step = max(
            1,
            max(image_array.shape) // 150
        )

        image_array = image_array[::step, ::step]

        # Generate coordinate grids
        height, width = image_array.shape

        X, Y = np.meshgrid(
            np.arange(width),
            np.arange(height)
        )

        # Create 3D figure
        fig = plt.figure(figsize=(10, 7))

        ax = fig.add_subplot(
            111,
            projection="3d"
        )

        # Generate surface
        surface = ax.plot_surface(
            X,
            Y,
            image_array,
            cmap="viridis",
            edgecolor="none"
        )

        ax.set_title(
            "3D Representation of Processed Image"
        )

        ax.set_xlabel("X - Pixel Position")
        ax.set_ylabel("Y - Pixel Position")
        ax.set_zlabel("Pixel Intensity")

        fig.colorbar(
            surface,
            ax=ax,
            shrink=0.5,
            label="Pixel Intensity"
        )

        st.pyplot(
            fig,
            use_container_width=True
        )

        plt.close(fig)


        # ------------------------------------------
        # DOWNLOAD PROCESSED IMAGE
        # ------------------------------------------

        st.divider()

        output_buffer = io.BytesIO()

        processed_image.save(
            output_buffer,
            format="PNG"
        )

        st.download_button(
            label="⬇️ Download Processed Image",
            data=output_buffer.getvalue(),
            file_name="pragyanai_processed_image.png",
            mime="image/png",
            use_container_width=True
        )


    except Exception as e:

        st.error(
            f"Error processing image: {e}"
        )


else:

    # ----------------------------------------------
    # WELCOME SCREEN
    # ----------------------------------------------

    st.info(
        "Please upload an image using the sidebar "
        "to start image processing."
    )

    st.subheader(
        "Available Image Processing Operations"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("""
        **1. Grayscale**

        Convert a colour image into grayscale.

        **2. Blur**

        Reduce image details using Gaussian Blur.

        **3. Edge Detection**

        Identify boundaries and edges.
        """)

    with col2:

        st.markdown("""
        **4. Sharpening**

        Enhance image details.

        **5. Brightness**

        Increase or decrease image brightness.

        **6. Contrast**

        Adjust differences between light and dark regions.
        """)

    with col3:

        st.markdown("""
        **7. Rotation**

        Rotate an image by a selected angle.

        **8. Resizing**

        Change image dimensions.

        **9. Inversion**

        Invert image colours.
        """)

    st.markdown("""
    **10. 3D Image Visualization**

    Visualize pixel intensity as a three-dimensional surface.
    """)


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <p><b>PragyanAI</b> | Python & Computer Vision Lab</p>
        <p>Learn • Experiment • Build • Deploy</p>
    </div>
    """,
    unsafe_allow_html=True
)
