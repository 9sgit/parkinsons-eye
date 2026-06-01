import numpy as np
import pickle
from tensorflow import keras

# Parse X, Y, Z data streams from Arduino serial format
def parseSerialData(x_line, y_line, z_line):
    """
    Parse three lines from Arduino in format:
    X:val1,val2,val3,...
    Y:val1,val2,val3,...
    Z:val1,val2,val3,...
    
    Returns numpy arrays for x, y, z
    """
    try:
        # Remove prefix and split by commas
        x_values = [float(v) for v in x_line[2:].split(',')]
        y_values = [float(v) for v in y_line[2:].split(',')]
        z_values = [float(v) for v in z_line[2:].split(',')]
        
        return np.array(x_values), np.array(y_values), np.array(z_values)
    
    except (ValueError, IndexError) as e:
        print(f"Error parsing serial data: {e}")
        return None, None, None


# Convert raw x, y, z arrays into model input format
def prepareModelInput(x, y, z, targetLength=100):
    """
    Stack x, y, z into (samples, 3) array and prepare for CNN input
    Handles padding/truncation to match target length
    """
    # Stack the three axes into columns
    dataSequence = np.column_stack((x, y, z))
    
    # Pad or truncate to target length
    lengthSequence = len(dataSequence)
    
    if lengthSequence < targetLength:
        paddingLength = targetLength - lengthSequence
        padList = np.zeros((paddingLength, 3))
        dataSequence = np.vstack((dataSequence, padList))
    elif lengthSequence > targetLength:
        dataSequence = dataSequence[:targetLength, :]
    
    # Add batch dimension: (1, 100, 3)
    dataSequence = np.expand_dims(dataSequence, axis=0)
    
    return dataSequence


# Load the label encoder
def loadEncoder(encoderPath):
    try:
        with open(encoderPath, 'rb') as file:
            encoder = pickle.load(file)
            return encoder
    except FileNotFoundError:
        print(f"Encoder file {encoderPath} not found.")
        return None


# Predict from raw x, y, z arrays
def predictFromArrays(model, encoder, x, y, z, targetLength=100):
    """
    Make prediction from x, y, z numpy arrays
    Returns predicted class and probability dictionary
    """
    # Prepare input
    inputData = prepareModelInput(x, y, z, targetLength)
    
    # Make prediction
    predictionProbabilities = model.predict(inputData, verbose=0)
    
    # Extract probabilities for each class
    results = {}
    maxProb = 0
    predictedClass = None
    
    for i, className in enumerate(encoder.classes_):
        probability = float(predictionProbabilities[0][i] * 100)
        results[className] = probability
        
        # Track the predicted class
        if probability > maxProb:
            maxProb = probability
            predictedClass = className
    
    return predictedClass, results


# Main prediction function (for testing with serial lines)
def predictFromSerialLines(modelPath, x_line, y_line, z_line, encoderPath='labelEncoder.pkl', targetLength=100):
    """
    Main prediction function that takes three serial lines:
    X:val1,val2,...
    Y:val1,val2,...
    Z:val1,val2,...
    """
    # Load model
    print(f"Loading model from {modelPath}...")
    model = keras.models.load_model(modelPath)
    
    # Load encoder
    print(f"Loading encoder from {encoderPath}...")
    encoder = loadEncoder(encoderPath)
    
    if encoder is None:
        print("Could not load encoder. Exiting...")
        return None, None
    
    # Parse the data
    print("Parsing serial data...")
    x, y, z = parseSerialData(x_line, y_line, z_line)
    
    if x is None:
        print("Could not parse data. Exiting...")
        return None, None
    
    # Make prediction
    print("Making prediction...")
    predictedClass, results = predictFromArrays(model, encoder, x, y, z, targetLength)
    
    # Display results
    print("\n" + "="*60)
    print("PREDICTION RESULTS - PROBABILITY BREAKDOWN")
    print("="*60)
    
    for className, probability in results.items():
        # Create visual bar
        barLength = int(probability / 2)  # Scale to 50 chars max
        bar = "█" * barLength
        
        print(f"{className:20} | {bar} {probability:.2f}%")
    
    print("="*60)
    print(f"PREDICTED CLASS: {predictedClass}")
    print(f"CONFIDENCE: {results[predictedClass]:.2f}%")
    print("="*60)
    
    return predictedClass, results


if __name__ == "__main__":
    # Test with example data
    modelPath = 'parkinsonsEye.keras'
    encoderPath = 'labelEncoder.pkl'
    
    # Example serial lines from Arduino
    x_line = "X:-0.336,-0.336,-0.113,-0.072,-0.090,-0.061,-0.007,0.047,0.047,0.095,0.119,0.108,0.075,0.044,0.022,0.006,0.006,-0.004,-0.041,-0.185,-0.072,-0.057,-0.057,-0.055,-0.055,-0.049,-0.045,-0.032,-0.020,-0.031,-0.040,-0.040,-0.052,-0.057,-0.048,-0.060,-0.060,-0.056,-0.049,-0.049,-0.045,-0.026,-0.013,-0.016,-0.025,-0.034,-0.034,-0.033,-0.037,-0.041,-0.036,-0.032,-0.025,-0.025,-0.026,-0.025,-0.020,-0.016,-0.031,-0.023,-0.029,-0.029,-0.029,-0.025,-0.023,-0.017,-0.016,-0.017,-0.015,-0.015,-0.016,-0.010,-0.016,-0.023,-0.025,-0.025,-0.025,-0.029,-0.025,-0.018,-0.021,-0.029,-0.029,-0.029,-0.026,-0.032,-0.016,-0.029,-0.016,-0.015,-0.018,-0.018,-0.023,-0.024,-0.025,-0.032,-0.042,-0.045,-0.037,-0.037"
    
    y_line = "Y:-0.276,-0.276,-0.109,-0.009,-0.001,-0.106,-0.264,-0.400,-0.400,-0.506,-0.552,-0.537,-0.473,-0.381,-0.369,-0.354,-0.354,-0.352,-0.133,0.142,-0.132,-0.144,-0.138,-0.161,-0.161,-0.197,-0.217,-0.241,-0.266,-0.264,-0.244,-0.244,-0.207,-0.234,-0.231,-0.208,-0.208,-0.213,-0.232,-0.232,-0.253,-0.281,-0.308,-0.296,-0.272,-0.260,-0.260,-0.253,-0.244,-0.241,-0.249,-0.265,-0.281,-0.281,-0.276,-0.272,-0.269,-0.268,-0.271,-0.269,-0.260,-0.260,-0.273,-0.272,-0.268,-0.272,-0.281,-0.285,-0.288,-0.288,-0.284,-0.288,-0.281,-0.273,-0.269,-0.268,-0.268,-0.276,-0.281,-0.284,-0.272,-0.264,-0.263,-0.263,-0.264,-0.260,-0.280,-0.292,-0.292,-0.287,-0.284,-0.284,-0.290,-0.301,-0.297,-0.265,-0.237,-0.228,-0.247,-0.247"
    
    z_line = "Z:1.166,1.166,1.167,1.183,1.227,1.246,1.287,1.328,1.328,1.343,1.344,1.308,1.264,1.334,1.318,1.308,1.308,1.246,1.191,1.291,1.251,1.257,1.275,1.271,1.271,1.283,1.288,1.305,1.315,1.302,1.288,1.288,1.272,1.243,1.295,1.265,1.272,1.270,1.264,1.264,1.279,1.287,1.303,1.305,1.299,1.276,1.276,1.273,1.270,1.260,1.276,1.283,1.286,1.286,1.283,1.292,1.292,1.292,1.256,1.287,1.278,1.278,1.260,1.260,1.283,1.288,1.287,1.286,1.279,1.279,1.273,1.295,1.292,1.292,1.279,1.251,1.251,1.244,1.262,1.283,1.292,1.279,1.272,1.272,1.286,1.287,1.284,1.255,1.304,1.294,1.263,1.263,1.264,1.270,1.267,1.265,1.265,1.279,1.295,1.295"
    
    predictedClass, probabilities = predictFromSerialLines(modelPath, x_line, y_line, z_line, encoderPath)
    
    if probabilities is not None:
        print("\nAccess individual probabilities:")
        for className, prob in probabilities.items():
            print(f"  {className}: {prob:.2f}%")