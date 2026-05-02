HOW TO RUN THIS PROJECT ON WINDOWS

1. Put these files in the SAME folder as your dataset files:
   - app.py
   - train_model.py
   - requirements.txt
   - positive.review
   - negative.review
   - positive(1).review
   - negative(1).review
   - etc.

2. Open Command Prompt in that folder.

3. Install requirements:
   pip install -r requirements.txt

4. Train the model:
   python train_model.py

5. Run the website:
   python app.py

6. Open browser:
   http://127.0.0.1:5000/

IMPORTANT:
Do not run only app.py before train_model.py, because app.py needs model.pkl.
