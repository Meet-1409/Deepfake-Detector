# Real-Lens AI - Deepfake Detection System

A web-based deepfake detection platform powered by MesoNet neural network architecture. This system analyzes uploaded images to determine if they have been digitally manipulated or are authentic.

## Features

- **AI-Powered Detection**: Uses MesoNet convolutional neural network specifically designed for deepfake detection
- **Web Interface**: Modern, responsive web application with drag-and-drop functionality
- **Real-time Analysis**: Fast image processing with confidence scoring
- **User Feedback System**: Continuous learning through user corrections
- **Multiple Model Support**: Pre-trained weights for different deepfake detection scenarios

## Technical Specifications

- **Overall Accuracy**: 78.8%
- **Real Image Detection**: 94.1% accuracy
- **Fake Image Detection**: 62.5% accuracy
- **Processing Time**: Under 3 seconds per image
- **Supported Formats**: JPG, PNG, JPEG

## Technology Stack

- **Backend**: Python Flask
- **Machine Learning**: TensorFlow/Keras
- **Neural Network**: MesoNet Architecture
- **Frontend**: HTML5, CSS3, JavaScript
- **Animations**: GSAP
- **Image Processing**: OpenCV
- **Data Analysis**: NumPy, scikit-learn

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup Instructions

1. Clone the repository:
```bash
git clone https://github.com/Meet-1409/Deepfake-Detector.git
cd Deepfake-Detector
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

3. Run the application:
```bash
python app.py
```

4. Open your web browser and navigate to `http://localhost:5000`

## Usage

1. **Upload Image**: Drag and drop an image or click to browse and select
2. **Analysis**: The system processes the image using the MesoNet model
3. **Results**: View the detection result with confidence score
4. **Feedback**: Provide corrections to help improve the model
5. **Test Another**: Upload additional images for testing

## Model Architecture

The system uses MesoNet, a specialized convolutional neural network designed for deepfake detection:

- **Input Layer**: 256x256x3 RGB images
- **Convolutional Blocks**: Two blocks with batch normalization and ReLU activation
- **Dense Layers**: Fully connected layers for classification
- **Output**: Binary classification (Real/Edited) with confidence score

## Project Structure

```
Deepfake-Detector/
├── app.py                 # Main Flask application
├── templates/
│   └── index.html        # Web interface
├── static/
│   └── style.css         # Styling and animations
├── pretrained/           # Pre-trained model weights
│   ├── Meso4_F2F.h5
│   ├── Meso4_DF.h5
│   ├── MesoInception_F2F.h5
│   └── MesoInception_DF.h5
├── dataset/              # Sample images for testing
│   ├── Real/
│   └── Edited/
├── feedback_data/        # User feedback storage
├── logs/                 # Application logs
└── uploads/              # Temporary upload storage
```

## API Endpoints

- `GET /` - Main web interface
- `POST /upload` - Image upload and analysis
- `POST /feedback` - User feedback submission
- `POST /retrain` - Model retraining trigger

## Contributing

Contributions are welcome. Please follow these steps:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## Research Credits

This project builds upon the MesoNet architecture developed by Darius Afchar et al. The original research paper introduced specialized CNN architectures for deepfake detection.

## Technical Improvements Made

- Model architecture optimization for better accuracy
- Threshold tuning from 0.5 to 0.620 for balanced performance
- Image preprocessing pipeline with BGR to RGB conversion
- Web interface with modern UX/UI design
- Feedback system for continuous model improvement

## Performance Metrics

The current model achieves:
- Balanced accuracy across real and fake images
- Optimized threshold for production use
- Fast inference time suitable for web deployment
- Robust preprocessing pipeline

## Future Enhancements

- Video deepfake detection support
- Mobile application development
- Real-time camera analysis
- Advanced model ensemble techniques
- API for third-party integration

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Author

**Meet Sutariya**
- LinkedIn: [meet-sutariya-148a16288](https://www.linkedin.com/in/meet-sutariya-148a16288)
- GitHub: [Meet-1409](https://github.com/Meet-1409)
- Email: meetsutariya@gmail.com

## Acknowledgments

- MesoNet research team for the foundational architecture
- TensorFlow and Keras communities
- Open source contributors and libraries used in this project
