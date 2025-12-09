from flask import Flask, render_template, request, redirect, url_for
import os
from datetime import datetime
from web.utils.predictor import ForgeryPredictor
from werkzeug.utils import secure_filename

# Initialize Flask app with correct template folder
app = Flask(__name__, 
            template_folder='web/templates',
            static_folder='web/static')

app.config['UPLOAD_FOLDER'] = 'web/static/uploads'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Ensure upload directory exists
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

predictor = ForgeryPredictor()

@app.route('/', methods=['GET', 'POST'])
def home():
    if request.method == 'POST':
        try:
            if 'file' not in request.files:
                return render_template('result.html', error='No file uploaded')
            
            file = request.files['file']
            if file.filename == '':
                return render_template('result.html', error='No file selected')
            
            if not file.filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                return render_template('result.html', error='Invalid file type. Please upload a PNG, JPG, or JPEG image.')
            
            # Save the uploaded file
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            # Process the image
            prediction, confidence, visuals, dip_features = predictor.process_upload(file_path)

            return render_template('result.html',
                                prediction=prediction,
                                confidence=confidence,
                                cnn_visuals=visuals,
                                dip_features=dip_features,
                                result_class='authentic' if prediction == 'Authentic' else 'tampered',
                                filename=filename,
                                analysis_date=datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
            
        except Exception as e:
            return render_template('result.html', error=str(e))
    
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True)
