# -*- coding: utf-8 -*-
"""Data Analysis Workshop - Kelompok 13"""

# Import libraries
import os
import json
import numpy as np
import pandas as pd
from flask import Flask, render_template, request, jsonify, session
import math
from collections import Counter
import threading
import qrcode
import base64
from io import BytesIO
import random
import time

# Create Flask app
app = Flask(__name__)
app.secret_key = 'data_analysis_workshop_secret_key'

# Generate QR Code
def generate_qr_code(data):
    qr = qrcode.QRCode(
        version=1,
        error_correction=qrcode.constants.ERROR_CORRECT_L,
        box_size=10,
        border=4,
    )
    qr.add_data(data)
    qr.make(fit=True)
    
    img = qr.make_image(fill_color="white", back_color="#0d6efd")
    buffered = BytesIO()
    img.save(buffered, format="PNG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return f"data:image/png;base64,{img_str}"

# Generate QR code for team
team_info = """KELOMPOK 13 - DATA ANALYSIS WORKSHOP
Anggota:
1. Rizqi Malihatus Zahra Ramadhani (240210101073)
2. Adelia Nazwa Taruna (240210101121)
3. Umi Toriqotul Hidayah (240210101047)
Divisi SMK - Workshop Analisis Data"""
qr_code = generate_qr_code(team_info)

# Data storage
class DataStorage:
    def __init__(self):
        self.datasets = {}
        self.reports = {}
        self.game_sessions = {}

    def save_dataset(self, session_id, data):
        if session_id not in self.datasets:
            self.datasets[session_id] = []
        self.datasets[session_id] = data
        return True

    def get_dataset(self, session_id):
        return self.datasets.get(session_id, [])

    def save_report(self, session_id, report):
        if session_id not in self.reports:
            self.reports[session_id] = []
        self.reports[session_id].append(report)
        return True

    def save_game_session(self, session_id, game_data):
        if session_id not in self.game_sessions:
            self.game_sessions[session_id] = {}
        self.game_sessions[session_id] = game_data
        return True

    def get_game_session(self, session_id):
        return self.game_sessions.get(session_id, {})

storage = DataStorage()

# Statistics functions
class StatisticsCalculator:
    @staticmethod
    def mean(data):
        return sum(data) / len(data) if data else 0

    @staticmethod
    def median(data):
        sorted_data = sorted(data)
        n = len(sorted_data)
        if n == 0:
            return 0
        if n % 2 == 0:
            return (sorted_data[n//2 - 1] + sorted_data[n//2]) / 2
        else:
            return sorted_data[n//2]

    @staticmethod
    def mode(data):
        if not data:
            return "N/A"
        count = Counter(data)
        max_count = max(count.values())
        modes = [k for k, v in count.items() if v == max_count]
        return modes[0] if len(modes) == 1 else f"Multiple: {modes}"

    @staticmethod
    def standard_deviation(data):
        if len(data) < 2:
            return 0
        mean_val = StatisticsCalculator.mean(data)
        variance = sum((x - mean_val) ** 2 for x in data) / (len(data) - 1)
        return math.sqrt(variance)

    @staticmethod
    def range(data):
        return max(data) - min(data) if data else 0

# Forecasting functions
class Forecasting:
    @staticmethod
    def linear_regression(x_data, y_data):
        n = len(x_data)
        if n < 2:
            return None, None, None

        x_mean = sum(x_data) / n
        y_mean = sum(y_data) / n

        numerator = sum((x_data[i] - x_mean) * (y_data[i] - y_mean) for i in range(n))
        denominator = sum((x_data[i] - x_mean) ** 2 for i in range(n))

        if denominator == 0:
            return 0, y_mean, 0

        slope = numerator / denominator
        intercept = y_mean - slope * x_mean

        # Calculate R-squared
        y_pred = [slope * x + intercept for x in x_data]
        ss_res = sum((y_data[i] - y_pred[i]) ** 2 for i in range(n))
        ss_tot = sum((y_data[i] - y_mean) ** 2 for i in range(n))
        r_squared = 1 - (ss_res / ss_tot) if ss_tot != 0 else 0

        return slope, intercept, r_squared

    @staticmethod
    def predict(slope, intercept, x_values):
        return [slope * x + intercept for x in x_values]

# Data cleaning functions
class DataCleaner:
    @staticmethod
    def handle_missing_values(data, method='mean'):
        if not data:
            return data

        clean_data = [x for x in data if x is not None]

        if method == 'mean' and clean_data:
            fill_value = sum(clean_data) / len(clean_data)
        elif method == 'median' and clean_data:
            sorted_data = sorted(clean_data)
            n = len(sorted_data)
            fill_value = sorted_data[n//2] if n % 2 == 1 else (sorted_data[n//2 - 1] + sorted_data[n//2]) / 2
        else:
            fill_value = 0

        return [x if x is not None else fill_value for x in data]

    @staticmethod
    def normalize_data(data, method='minmax'):
        if not data:
            return data

        if method == 'minmax':
            min_val = min(data)
            max_val = max(data)
            if max_val == min_val:
                return [0.5] * len(data)
            return [(x - min_val) / (max_val - min_val) for x in data]

        elif method == 'zscore':
            mean_val = sum(data) / len(data)
            std_val = math.sqrt(sum((x - mean_val) ** 2 for x in data) / len(data))
            if std_val == 0:
                return [0] * len(data)
            return [(x - mean_val) / std_val for x in data]

        return data

# Correlation analysis
class CorrelationAnalysis:
    @staticmethod
    def pearson_correlation(x_data, y_data):
        n = len(x_data)
        if n != len(y_data) or n < 2:
            return 0

        x_mean = sum(x_data) / n
        y_mean = sum(y_data) / n

        numerator = sum((x_data[i] - x_mean) * (y_data[i] - y_mean) for i in range(n))
        denominator_x = math.sqrt(sum((x_data[i] - x_mean) ** 2 for i in range(n)))
        denominator_y = math.sqrt(sum((y_data[i] - y_mean) ** 2 for i in range(n)))

        if denominator_x == 0 or denominator_y == 0:
            return 0

        return numerator / (denominator_x * denominator_y)

# Game classes
class StatisticsGame:
    def __init__(self):
        self.questions = []
        self.current_question = 0
        self.score = 0
        self.generate_questions()
    
    def generate_questions(self):
        # Generate 15 random questions about statistics
        self.questions = [
            {
                'question': 'Apa yang dimaksud dengan mean dalam statistika?',
                'options': [
                    'Nilai tengah dari data yang diurutkan',
                    'Nilai yang paling sering muncul',
                    'Rata-rata dari sekumpulan data',
                    'Selisih antara nilai terbesar dan terkecil'
                ],
                'correct': 2,
                'explanation': 'Mean adalah rata-rata dari sekumpulan data, dihitung dengan menjumlahkan semua nilai kemudian dibagi dengan jumlah data.'
            },
            {
                'question': 'Jika data kita adalah [5, 7, 3, 9, 5], berapa mediannya?',
                'options': ['5', '6', '7', '9'],
                'correct': 0,
                'explanation': 'Setelah diurutkan: [3, 5, 5, 7, 9]. Median adalah nilai tengah, yaitu 5.'
            },
            {
                'question': 'Apa yang diukur oleh standar deviasi?',
                'options': [
                    'Rata-rata data',
                    'Nilai tengah data',
                    'Seberapa tersebar data dari mean',
                    'Nilai maksimum data'
                ],
                'correct': 2,
                'explanation': 'Standar deviasi mengukur seberapa tersebar data dari nilai rata-ratanya.'
            },
            {
                'question': 'Dalam dataset [2, 4, 4, 6, 8], berapa modusnya?',
                'options': ['2', '4', '6', '8'],
                'correct': 1,
                'explanation': 'Modus adalah nilai yang paling sering muncul. Angka 4 muncul dua kali, lebih sering dari yang lain.'
            },
            {
                'question': 'Apa fungsi dari range dalam statistika?',
                'options': [
                    'Mengukur pusat data',
                    'Menunjukkan sebaran data secara keseluruhan',
                    'Menghitung rata-rata',
                    'Mencari nilai tengah'
                ],
                'correct': 1,
                'explanation': 'Range mengukur sebaran data secara keseluruhan dengan menghitung selisih antara nilai maksimum dan minimum.'
            },
            {
                'question': 'Jika mean dari 5 angka adalah 10, dan 4 angka tersebut adalah 8, 9, 11, 12, berapa angka kelima?',
                'options': ['8', '9', '10', '11'],
                'correct': 2,
                'explanation': 'Total 5 angka = 5 × 10 = 50. Total 4 angka = 8+9+11+12 = 40. Jadi angka kelima = 50-40 = 10.'
            },
            {
                'question': 'Apa perbedaan utama antara populasi dan sampel?',
                'options': [
                    'Populasi lebih kecil dari sampel',
                    'Sampel adalah bagian dari populasi',
                    'Tidak ada perbedaan',
                    'Sampel selalu mewakili seluruh populasi'
                ],
                'correct': 1,
                'explanation': 'Sampel adalah bagian dari populasi yang dipilih untuk mewakili keseluruhan populasi.'
            },
            {
                'question': 'Manakah yang merupakan ukuran pemusatan data?',
                'options': ['Range', 'Variansi', 'Mean', 'Standar Deviasi'],
                'correct': 2,
                'explanation': 'Mean, median, dan modus adalah ukuran pemusatan data, sedangkan range, variansi, dan standar deviasi adalah ukuran penyebaran.'
            },
            {
                'question': 'Jika semua nilai dalam dataset sama, berapa standar deviasinya?',
                'options': ['0', '1', 'Sama dengan mean', 'Tidak dapat dihitung'],
                'correct': 0,
                'explanation': 'Jika semua nilai sama, tidak ada variasi, sehingga standar deviasi = 0.'
            },
            {
                'question': 'Apa yang dimaksud dengan outlier?',
                'options': [
                    'Nilai rata-rata',
                    'Nilai yang sangat berbeda dari data lainnya',
                    'Nilai tengah',
                    'Nilai yang paling sering muncul'
                ],
                'correct': 1,
                'explanation': 'Outlier adalah nilai yang sangat berbeda dari data lainnya, bisa jauh lebih besar atau jauh lebih kecil.'
            },
            {
                'question': 'Apa yang dimaksud dengan kuartil pertama (Q1)?',
                'options': [
                    'Nilai tengah dari seluruh data',
                    'Nilai yang membagi 25% data terendah',
                    'Nilai yang membagi 75% data terendah',
                    'Nilai maksimum dalam data'
                ],
                'correct': 1,
                'explanation': 'Kuartil pertama (Q1) adalah nilai yang membagi 25% data terendah dari 75% data tertinggi.'
            },
            {
                'question': 'Jika variansi dari suatu dataset adalah 16, berapa standar deviasinya?',
                'options': ['2', '4', '8', '16'],
                'correct': 1,
                'explanation': 'Standar deviasi adalah akar kuadrat dari variansi. √16 = 4.'
            },
            {
                'question': 'Apa yang dimaksud dengan distribusi normal?',
                'options': [
                    'Distribusi dengan mean, median, dan modus yang sama',
                    'Distribusi yang miring ke kiri',
                    'Distribusi dengan outlier banyak',
                    'Distribusi yang tidak simetris'
                ],
                'correct': 0,
                'explanation': 'Distribusi normal adalah distribusi simetris dimana mean, median, dan modus memiliki nilai yang sama.'
            },
            {
                'question': 'Apa fungsi dari histogram?',
                'options': [
                    'Menampilkan trend data over time',
                    'Menunjukkan distribusi frekuensi data',
                    'Membandingkan data kategorikal',
                    'Menampilkan korelasi antara dua variabel'
                ],
                'correct': 1,
                'explanation': 'Histogram digunakan untuk menunjukkan distribusi frekuensi data dengan mengelompokkan data ke dalam interval-interval.'
            },
            {
                'question': 'Jika data memiliki skewness positif, apa artinya?',
                'options': [
                    'Ekor distribusi memanjang ke kiri',
                    'Ekor distribusi memanjang ke kanan',
                    'Distribusi simetris',
                    'Tidak ada outlier'
                ],
                'correct': 1,
                'explanation': 'Skewness positif berarti ekor distribusi memanjang ke kanan, dan sebagian besar data terkumpul di sebelah kiri.'
            }
        ]
        random.shuffle(self.questions)  # Acak urutan pertanyaan
    
    def get_current_question(self):
        if self.current_question < len(self.questions):
            return self.questions[self.current_question]
        return None
    
    def check_answer(self, answer_index):
        current = self.get_current_question()
        if current and int(answer_index) == current['correct']:
            self.score += 10
            return True, current['explanation']
        return False, current['explanation'] if current else "Tidak ada pertanyaan"
    
    def next_question(self):
        self.current_question += 1
        return self.current_question < len(self.questions)
    
    def get_score(self):
        return self.score
    
    def reset_game(self):
        self.current_question = 0
        self.score = 0
        random.shuffle(self.questions)

class MultiplayerGame:
    def __init__(self):
        self.players = {}
        self.current_question = 0
        self.questions = []
        self.game_started = False
        self.generate_questions()
    
    def generate_questions(self):
        # Generate 15 questions for multiplayer
        self.questions = [
            {
                'question': 'Hitung mean dari: 15, 20, 25, 30, 35',
                'answer': 25,
                'type': 'numeric',
                'explanation': 'Mean = (15+20+25+30+35)/5 = 125/5 = 25'
            },
            {
                'question': 'Hitung median dari: 12, 18, 22, 27, 31, 40',
                'answer': 24.5,
                'type': 'numeric',
                'explanation': 'Data terurut: 12, 18, 22, 27, 31, 40. Median = (22+27)/2 = 49/2 = 24.5'
            },
            {
                'question': 'Hitung range dari: 45, 32, 67, 23, 89',
                'answer': 66,
                'type': 'numeric',
                'explanation': 'Range = Nilai terbesar - Nilai terkecil = 89 - 23 = 66'
            },
            {
                'question': 'Jika mean dari 4 angka adalah 15, dan tiga angka adalah 12, 16, 14, berapa angka keempat?',
                'answer': 18,
                'type': 'numeric',
                'explanation': 'Total 4 angka = 4 × 15 = 60. Total 3 angka = 12+16+14 = 42. Angka keempat = 60-42 = 18'
            },
            {
                'question': 'Hitung modus dari: 7, 8, 7, 9, 8, 7, 10',
                'answer': 7,
                'type': 'numeric',
                'explanation': '7 muncul 3 kali, 8 muncul 2 kali, 9 dan 10 muncul 1 kali. Modus = 7'
            },
            {
                'question': 'Hitung mean dari: 5, 10, 15, 20, 25, 30',
                'answer': 17.5,
                'type': 'numeric',
                'explanation': 'Mean = (5+10+15+20+25+30)/6 = 105/6 = 17.5'
            },
            {
                'question': 'Hitung median dari: 8, 3, 9, 1, 7, 4, 6',
                'answer': 6,
                'type': 'numeric',
                'explanation': 'Data terurut: 1, 3, 4, 6, 7, 8, 9. Median = 6 (nilai tengah)'
            },
            {
                'question': 'Hitung range dari: 100, 85, 92, 78, 95',
                'answer': 22,
                'type': 'numeric',
                'explanation': 'Range = 100 - 78 = 22'
            },
            {
                'question': 'Jika mean dari 6 angka adalah 20, dan lima angka adalah 18, 22, 19, 21, 20, berapa angka keenam?',
                'answer': 20,
                'type': 'numeric',
                'explanation': 'Total 6 angka = 6 × 20 = 120. Total 5 angka = 18+22+19+21+20 = 100. Angka keenam = 120-100 = 20'
            },
            {
                'question': 'Hitung modus dari: 3, 5, 3, 7, 5, 3, 9, 5, 3',
                'answer': 3,
                'type': 'numeric',
                'explanation': '3 muncul 4 kali, 5 muncul 3 kali, 7 dan 9 muncul 1 kali. Modus = 3'
            },
            {
                'question': 'Hitung mean dari: 2.5, 3.5, 4.5, 5.5, 6.5',
                'answer': 4.5,
                'type': 'numeric',
                'explanation': 'Mean = (2.5+3.5+4.5+5.5+6.5)/5 = 22.5/5 = 4.5'
            },
            {
                'question': 'Hitung median dari: 11, 15, 19, 23, 27, 31, 35',
                'answer': 23,
                'type': 'numeric',
                'explanation': 'Data terurut: 11, 15, 19, 23, 27, 31, 35. Median = 23 (nilai tengah)'
            },
            {
                'question': 'Hitung range dari: 45.5, 32.2, 67.8, 23.1, 89.9',
                'answer': 66.8,
                'type': 'numeric',
                'explanation': 'Range = 89.9 - 23.1 = 66.8'
            },
            {
                'question': 'Jika mean dari 5 angka adalah 12, dan empat angka adalah 10, 11, 13, 14, berapa angka kelima?',
                'answer': 12,
                'type': 'numeric',
                'explanation': 'Total 5 angka = 5 × 12 = 60. Total 4 angka = 10+11+13+14 = 48. Angka kelima = 60-48 = 12'
            },
            {
                'question': 'Hitung modus dari: 2, 4, 2, 6, 4, 8, 2, 4, 6, 2',
                'answer': 2,
                'type': 'numeric',
                'explanation': '2 muncul 4 kali, 4 muncul 3 kali, 6 muncul 2 kali, 8 muncul 1 kali. Modus = 2'
            }
        ]
        random.shuffle(self.questions)  # Acak urutan pertanyaan
    
    def add_player(self, player_id, player_name):
        self.players[player_id] = {
            'name': player_name,
            'score': 0,
            'current_answer': None,
            'answered': False
        }
    
    def get_current_question(self):
        if self.current_question < len(self.questions):
            return self.questions[self.current_question]
        return None
    
    def submit_answer(self, player_id, answer):
        if player_id in self.players:
            self.players[player_id]['current_answer'] = answer
            self.players[player_id]['answered'] = True
            
            # Check if all players have answered
            all_answered = all(player['answered'] for player in self.players.values())
            return all_answered
        return False
    
    def evaluate_answers(self):
        current_q = self.get_current_question()
        if not current_q:
            return
        
        correct_answer = current_q['answer']
        
        for player_id, player_data in self.players.items():
            if player_data['current_answer'] is not None:
                try:
                    player_answer = float(player_data['current_answer'])
                    if abs(player_answer - correct_answer) < 0.01:  # Allow small floating point differences
                        player_data['score'] += 20
                except:
                    pass
        
        # Reset for next question
        for player in self.players.values():
            player['current_answer'] = None
            player['answered'] = False
        
        self.current_question += 1
    
    def get_leaderboard(self):
        sorted_players = sorted(self.players.items(), key=lambda x: x[1]['score'], reverse=True)
        return sorted_players
    
    def is_game_over(self):
        return self.current_question >= len(self.questions)
    
    def reset_game(self):
        self.current_question = 0
        for player in self.players.values():
            player['score'] = 0
            player['current_answer'] = None
            player['answered'] = False
        self.game_started = False
        random.shuffle(self.questions)  # Acak urutan pertanyaan

# Routes
@app.route('/')
def index():
    return f'''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Data Analysis Workshop</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            body {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }}
            .navbar-brand {{ 
                font-weight: bold; 
                font-size: 1.5rem;
            }}
            .feature-card {{ 
                transition: transform 0.3s, box-shadow 0.3s;
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
                border: none;
                border-radius: 15px;
                overflow: hidden;
            }}
            .feature-card:hover {{ 
                transform: translateY(-10px);
                box-shadow: 0 15px 30px rgba(0, 0, 0, 0.2);
            }}
            .stat-card {{ 
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                color: white; 
                border-radius: 15px;
            }}
            .main-container {{
                background: rgba(255, 255, 255, 0.1);
                backdrop-filter: blur(15px);
                border-radius: 20px;
                padding: 30px;
                margin-top: 20px;
                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.1);
                border: 1px solid rgba(255, 255, 255, 0.2);
            }}
            .team-section {{
                background: rgba(255, 255, 255, 0.95);
                border-radius: 15px;
                padding: 25px;
                margin-top: 30px;
            }}
            .qr-code {{
                background: white;
                padding: 15px;
                border-radius: 10px;
                display: inline-block;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
            }}
            .nav-link {{
                border-radius: 10px;
                margin: 0 5px;
                transition: all 0.3s;
            }}
            .nav-link:hover {{
                background: rgba(255, 255, 255, 0.2);
                transform: translateY(-2px);
            }}
            .btn {{
                border-radius: 10px;
                font-weight: 600;
                transition: all 0.3s;
            }}
            .btn:hover {{
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
            }}
            .card {{
                border: none;
                border-radius: 15px;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
                transition: all 0.3s;
            }}
            .card:hover {{
                box-shadow: 0 10px 25px rgba(0, 0, 0, 0.15);
            }}
            .card-header {{
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-radius: 15px 15px 0 0 !important;
                border: none;
                font-weight: 600;
            }}
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark" style="background: rgba(0, 0, 0, 0.2); backdrop-filter: blur(10px);">
            <div class="container">
                <a class="navbar-brand" href="#">
                    📊 Data Analysis Workshop
                </a>
                <span class="navbar-text" style="font-weight: 500;">Kelompok 13 - Divisi SMK</span>
            </div>
        </nav>

        <div class="container">
            <div class="main-container">
                <div class="row">
                    <div class="col-md-8 mx-auto text-center text-white">
                        <h1 class="mb-4" style="font-weight: 700; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);">
                            Selamat Datang di Data Analysis Workshop
                        </h1>
                        <p class="lead" style="font-size: 1.2rem; text-shadow: 1px 1px 2px rgba(0,0,0,0.3);">
                            Alat analisis data sederhana untuk pembelajaran statistik dan visualisasi
                        </p>
                    </div>
                </div>

                <div class="row mt-5">
                    <div class="col-md-3 mb-4">
                        <div class="card feature-card h-100">
                            <div class="card-body text-center">
                                <div style="font-size: 3rem; margin-bottom: 1rem;">📈</div>
                                <h5 class="card-title" style="color: #667eea;">Dashboard Analisis</h5>
                                <p class="card-text text-muted">Analisis statistik deskriptif dan visualisasi data</p>
                                <a href="/dashboard" class="btn btn-primary">Buka Dashboard</a>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3 mb-4">
                        <div class="card feature-card h-100">
                            <div class="card-body text-center">
                                <div style="font-size: 3rem; margin-bottom: 1rem;">🔮</div>
                                <h5 class="card-title" style="color: #28a745;">Forecasting</h5>
                                <p class="card-text text-muted">Prediksi data menggunakan regresi linear</p>
                                <a href="/forecast" class="btn btn-success">Mulai Forecasting</a>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3 mb-4">
                        <div class="card feature-card h-100">
                            <div class="card-body text-center">
                                <div style="font-size: 3rem; margin-bottom: 1rem;">🎮</div>
                                <h5 class="card-title" style="color: #ff6b6b;">Game Statistik</h5>
                                <p class="card-text text-muted">Belajar statistik dengan game interaktif</p>
                                <a href="/game" class="btn btn-danger">Mainkan Game</a>
                            </div>
                        </div>
                    </div>
                    <div class="col-md-3 mb-4">
                        <div class="card feature-card h-100">
                            <div class="card-body text-center">
                                <div style="font-size: 3rem; margin-bottom: 1rem;">📋</div>
                                <h5 class="card-title" style="color: #17a2b8;">Laporan</h5>
                                <p class="card-text text-muted">Generate laporan analisis data</p>
                                <a href="/report" class="btn btn-info">Buat Laporan</a>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="team-section">
                    <div class="row align-items-center">
                        <div class="col-md-8">
                            <h4 class="mb-4" style="color: #667eea; font-weight: 700;">Anggota Kelompok 13</h4>
                            <div class="row text-center">
                                <div class="col-md-4 mb-3">
                                    <div class="card h-100">
                                        <div class="card-body">
                                            <h6 style="color: #667eea;">Rizqi Malihatus Zahra Ramadhani</h6>
                                            <p class="text-muted">240210101073</p>
                                        </div>
                                    </div>
                                </div>
                                <div class="col-md-4 mb-3">
                                    <div class="card h-100">
                                        <div class="card-body">
                                            <h6 style="color: #667eea;">Adelia Nazwa Taruna</h6>
                                            <p class="text-muted">240210101121</p>
                                        </div>
                                    </div>
                                </div>
                                <div class="col-md-4 mb-3">
                                    <div class="card h-100">
                                        <div class="card-body">
                                            <h6 style="color: #667eea;">Umi Toriqotul Hidayah</h6>
                                            <p class="text-muted">240210101047</p>
                                        </div>
                                    </div>
                                </div>
                            </div>
                        </div>
                        <div class="col-md-4 text-center">
                            <div class="qr-code">
                                <img src="{qr_code}" alt="QR Code Kelompok 13" style="width: 200px; height: 200px;">
                                <p class="mt-2 text-muted" style="font-size: 0.9rem;">Scan untuk info tim</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>
    </body>
    </html>
    '''

@app.route('/dashboard')
def dashboard():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Dashboard - Data Analysis Workshop</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            body {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            .navbar {
                background: rgba(0, 0, 0, 0.2) !important;
                backdrop-filter: blur(10px);
            }
            .nav-link {
                border-radius: 10px;
                margin: 0 5px;
                transition: all 0.3s;
            }
            .nav-link:hover, .nav-link.active {
                background: rgba(255, 255, 255, 0.2);
                transform: translateY(-2px);
            }
            .card {
                border: none;
                border-radius: 15px;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
            }
            .card-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-radius: 15px 15px 0 0 !important;
                border: none;
                font-weight: 600;
            }
            .btn {
                border-radius: 10px;
                font-weight: 600;
                transition: all 0.3s;
            }
            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
            }
            .data-point { 
                cursor: pointer; 
                transition: all 0.3s;
            }
            .data-point:hover { 
                background-color: #f8f9fa;
                transform: translateX(5px);
            }
            .container {
                padding-top: 20px;
                padding-bottom: 20px;
            }
            h2 {
                color: white;
                font-weight: 700;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark">
            <div class="container">
                <a class="navbar-brand" href="/">
                    📊 Data Analysis Workshop
                </a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Home</a>
                    <a class="nav-link active" href="/dashboard">Dashboard</a>
                    <a class="nav-link" href="/forecast">Forecasting</a>
                    <a class="nav-link" href="/game">Game Statistik</a>
                    <a class="nav-link" href="/report">Laporan</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h2>Dashboard Analisis Data</h2>

            <div class="row mt-4">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Input Data</h5>
                        </div>
                        <div class="card-body">
                            <form id="dataForm">
                                <div class="mb-3">
                                    <label class="form-label">Masukkan data (pisahkan dengan koma):</label>
                                    <input type="text" class="form-control" id="dataInput"
                                           placeholder="Contoh: 10, 15, 20, 25, 30" value="10,15,20,25,30">
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Label data (opsional):</label>
                                    <input type="text" class="form-control" id="labelInput"
                                           placeholder="Contoh: A,B,C,D,E" value="A,B,C,D,E">
                                    <div class="form-text">Jika tidak diisi, akan menggunakan label default</div>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Atau upload file CSV:</label>
                                    <input type="file" class="form-control" id="csvFile" accept=".csv">
                                    <div class="form-text">
                                        Format CSV yang didukung:<br>
                                        • Satu kolom data: 10,15,20,25,30<br>
                                        • Dua kolom (label, nilai): A,10 B,15 C,20<br>
                                        • File dengan header: Data atau Value
                                    </div>
                                </div>
                                <button type="button" class="btn btn-primary" onclick="analyzeData()">Analisis Data</button>
                                <button type="button" class="btn btn-secondary" onclick="clearData()">Clear</button>
                            </form>
                        </div>
                    </div>
                </div>

                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Statistik Deskriptif</h5>
                        </div>
                        <div class="card-body">
                            <div id="statisticsResult">
                                <p class="text-muted">Masukkan data untuk melihat statistik...</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <div class="row mt-4">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Chart Batang</h5>
                        </div>
                        <div class="card-body">
                            <canvas id="barChart" height="200"></canvas>
                        </div>
                    </div>
                </div>
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Pie Chart</h5>
                        </div>
                        <div class="card-body">
                            <canvas id="pieChart" height="200"></canvas>
                        </div>
                    </div>
                </div>
            </div>

            <div class="row mt-4">
                <div class="col-md-12">
                    <div class="card">
                        <div class="card-header">
                            <h5>Data Points</h5>
                        </div>
                        <div class="card-body">
                            <div id="dataPoints">
                                <p class="text-muted">Data akan muncul di sini...</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script>
            let barChart = null;
            let pieChart = null;

            // Handle CSV file upload
            document.getElementById('csvFile').addEventListener('change', function(e) {
                const file = e.target.files[0];
                if (file) {
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        const csvData = e.target.result;
                        const rows = csvData.split('\\n').filter(row => row.trim() !== '');
                        const data = [];
                        const labels = [];
                        
                        // Check if CSV has header
                        const firstRow = rows[0].split(',');
                        const hasHeader = isNaN(parseFloat(firstRow[0].trim()));
                        
                        let startIndex = hasHeader ? 1 : 0;
                        
                        for (let i = startIndex; i < rows.length; i++) {
                            const columns = rows[i].split(',');
                            
                            if (columns.length === 1) {
                                // Single column (only data)
                                const value = parseFloat(columns[0].trim());
                                if (!isNaN(value)) {
                                    data.push(value);
                                    labels.push(`Data ${data.length}`);
                                }
                            } else if (columns.length >= 2) {
                                // Multiple columns (label and data)
                                const label = columns[0].trim();
                                const value = parseFloat(columns[1].trim());
                                if (!isNaN(value)) {
                                    data.push(value);
                                    labels.push(label || `Data ${data.length}`);
                                }
                            }
                        }
                        
                        if (data.length > 0) {
                            document.getElementById('dataInput').value = data.join(', ');
                            document.getElementById('labelInput').value = labels.join(', ');
                            analyzeData();
                        } else {
                            alert('Tidak ada data numerik yang ditemukan dalam file CSV');
                        }
                    };
                    reader.readAsText(file);
                }
            });

            function analyzeData() {
                const dataInput = document.getElementById('dataInput').value;
                const labelInput = document.getElementById('labelInput').value;

                const data = dataInput.split(',').map(x => parseFloat(x.trim()));
                const labels = labelInput.split(',').map(x => x.trim());

                // Validasi data
                if (data.some(isNaN)) {
                    alert('Data harus berupa angka!');
                    return;
                }

                // Jika label tidak diisi atau jumlah tidak sesuai, buat label default
                let finalLabels;
                if (labels.length === data.length && labelInput !== '') {
                    finalLabels = labels;
                } else {
                    finalLabels = data.map((_, i) => `Data ${i+1}`);
                    document.getElementById('labelInput').value = finalLabels.join(', ');
                }

                // Update statistics
                updateStatistics(data);

                // Update charts
                updateCharts(data, finalLabels);

                // Update data points
                updateDataPoints(data, finalLabels);
            }

            function updateStatistics(data) {
                const mean = data.reduce((a, b) => a + b, 0) / data.length;
                const sorted = [...data].sort((a, b) => a - b);
                const median = sorted.length % 2 === 0 ?
                    (sorted[sorted.length/2 - 1] + sorted[sorted.length/2]) / 2 :
                    sorted[Math.floor(sorted.length/2)];

                const mode = findMode(data);
                const range = Math.max(...data) - Math.min(...data);
                const stdDev = Math.sqrt(data.reduce((sq, n) => sq + Math.pow(n - mean, 2), 0) / data.length);

                document.getElementById('statisticsResult').innerHTML = `
                    <table class="table table-sm">
                        <tr><td><strong>Mean:</strong></td><td>${mean.toFixed(2)}</td></tr>
                        <tr><td><strong>Median:</strong></td><td>${median.toFixed(2)}</td></tr>
                        <tr><td><strong>Modus:</strong></td><td>${mode}</td></tr>
                        <tr><td><strong>Range:</strong></td><td>${range.toFixed(2)}</td></tr>
                        <tr><td><strong>Std Dev:</strong></td><td>${stdDev.toFixed(2)}</td></tr>
                        <tr><td><strong>Jumlah Data:</strong></td><td>${data.length}</td></tr>
                    </table>
                `;
            }

            function findMode(data) {
                const frequency = {};
                data.forEach(num => frequency[num] = (frequency[num] || 0) + 1);
                const maxFreq = Math.max(...Object.values(frequency));
                const modes = Object.keys(frequency).filter(num => frequency[num] === maxFreq);
                return modes.length === data.length ? 'Tidak ada modus' : modes.join(', ');
            }

            function updateCharts(data, labels) {
                // Bar Chart
                const barCtx = document.getElementById('barChart').getContext('2d');
                if (barChart) barChart.destroy();
                barChart = new Chart(barCtx, {
                    type: 'bar',
                    data: {
                        labels: labels,
                        datasets: [{
                            label: 'Data Values',
                            data: data,
                            backgroundColor: 'rgba(102, 126, 234, 0.7)',
                            borderColor: 'rgba(102, 126, 234, 1)',
                            borderWidth: 2,
                            borderRadius: 5
                        }]
                    },
                    options: {
                        responsive: true,
                        scales: {
                            y: {
                                beginAtZero: true,
                                grid: {
                                    color: 'rgba(0, 0, 0, 0.1)'
                                }
                            },
                            x: {
                                grid: {
                                    color: 'rgba(0, 0, 0, 0.1)'
                                }
                            }
                        }
                    }
                });

                // Pie Chart
                const pieCtx = document.getElementById('pieChart').getContext('2d');
                if (pieChart) pieChart.destroy();
                pieChart = new Chart(pieCtx, {
                    type: 'pie',
                    data: {
                        labels: labels,
                        datasets: [{
                            data: data,
                            backgroundColor: [
                                'rgba(102, 126, 234, 0.7)',
                                'rgba(118, 75, 162, 0.7)',
                                'rgba(135, 100, 184, 0.7)',
                                'rgba(153, 102, 255, 0.7)',
                                'rgba(174, 129, 255, 0.7)',
                                'rgba(255, 99, 132, 0.7)',
                                'rgba(54, 162, 235, 0.7)',
                                'rgba(255, 206, 86, 0.7)',
                                'rgba(75, 192, 192, 0.7)',
                                'rgba(153, 102, 255, 0.7)'
                            ],
                            borderWidth: 2,
                            borderColor: 'white'
                        }]
                    },
                    options: {
                        responsive: true,
                        plugins: {
                            legend: {
                                position: 'bottom'
                            }
                        }
                    }
                });
            }

            function updateDataPoints(data, labels) {
                let html = '<div class="table-responsive"><table class="table table-striped"><thead><tr><th>Label</th><th>Nilai</th></tr></thead><tbody>';
                data.forEach((value, index) => {
                    html += `<tr class="data-point" onclick="editDataPoint(${index})"><td>${labels[index]}</td><td>${value}</td></tr>`;
                });
                html += '</tbody></table></div>';

                document.getElementById('dataPoints').innerHTML = html;
            }

            function editDataPoint(index) {
                const newValue = prompt('Edit nilai data:');
                if (newValue && !isNaN(newValue)) {
                    const dataInput = document.getElementById('dataInput').value;
                    const dataArray = dataInput.split(',').map(x => x.trim());
                    dataArray[index] = newValue;
                    document.getElementById('dataInput').value = dataArray.join(', ');
                    analyzeData();
                }
            }

            function clearData() {
                document.getElementById('dataInput').value = '';
                document.getElementById('labelInput').value = '';
                document.getElementById('csvFile').value = '';
                document.getElementById('statisticsResult').innerHTML = '<p class="text-muted">Masukkan data untuk melihat statistik...</p>';
                document.getElementById('dataPoints').innerHTML = '<p class="text-muted">Data akan muncul di sini...</p>';
                if (barChart) barChart.destroy();
                if (pieChart) pieChart.destroy();
            }

            // Initialize with sample data
            analyzeData();
        </script>
    </body>
    </html>
    '''

@app.route('/forecast')
def forecast():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Forecasting - Data Analysis Workshop</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            body {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            .navbar {
                background: rgba(0, 0, 0, 0.2) !important;
                backdrop-filter: blur(10px);
            }
            .nav-link {
                border-radius: 10px;
                margin: 0 5px;
                transition: all 0.3s;
            }
            .nav-link:hover, .nav-link.active {
                background: rgba(255, 255, 255, 0.2);
                transform: translateY(-2px);
            }
            .card {
                border: none;
                border-radius: 15px;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
            }
            .card-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-radius: 15px 15px 0 0 !important;
                border: none;
                font-weight: 600;
            }
            .btn {
                border-radius: 10px;
                font-weight: 600;
                transition: all 0.3s;
            }
            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
            }
            .prediction-table { 
                font-size: 0.9em; 
            }
            .container {
                padding-top: 20px;
                padding-bottom: 20px;
            }
            h2 {
                color: white;
                font-weight: 700;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark">
            <div class="container">
                <a class="navbar-brand" href="/">
                    📊 Data Analysis Workshop
                </a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Home</a>
                    <a class="nav-link" href="/dashboard">Dashboard</a>
                    <a class="nav-link active" href="/forecast">Forecasting</a>
                    <a class="nav-link" href="/game">Game Statistik</a>
                    <a class="nav-link" href="/report">Laporan</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h2>Forecasting dengan Regresi Linear</h2>

            <div class="row mt-4">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Input Data Time Series</h5>
                        </div>
                        <div class="card-body">
                            <form id="forecastForm">
                                <div class="mb-3">
                                    <label class="form-label">Data Y (Nilai):</label>
                                    <input type="text" class="form-control" id="yData"
                                           placeholder="Contoh: 10,15,20,25,30" value="10,15,20,25,30">
                                    <div class="form-text">Masukkan nilai data time series</div>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Atau upload file CSV:</label>
                                    <input type="file" class="form-control" id="csvFileForecast" accept=".csv">
                                    <div class="form-text">
                                        Format CSV yang didukung:<br>
                                        • Satu kolom data: 10,15,20,25,30<br>
                                        • File dengan header: Data atau Value
                                    </div>
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Jumlah Prediksi:</label>
                                    <input type="number" class="form-control" id="predictionCount" value="3" min="1" max="10">
                                </div>
                                <button type="button" class="btn btn-primary" onclick="calculateForecast()">Hitung Prediksi</button>
                            </form>
                        </div>
                    </div>

                    <div class="card mt-4">
                        <div class="card-header">
                            <h5>Hasil Regresi</h5>
                        </div>
                        <div class="card-body">
                            <div id="regressionResults">
                                <p class="text-muted">Hasil regresi akan muncul di sini...</p>
                            </div>
                        </div>
                    </div>
                </div>

                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Grafik Forecasting</h5>
                        </div>
                        <div class="card-body">
                            <canvas id="forecastChart" height="300"></canvas>
                        </div>
                    </div>
                </div>
            </div>

            <div class="row mt-4">
                <div class="col-md-12">
                    <div class="card">
                        <div class="card-header">
                            <h5>Hasil Prediksi</h5>
                        </div>
                        <div class="card-body">
                            <div id="predictionResults">
                                <p class="text-muted">Hasil prediksi akan muncul di sini...</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script>
            let forecastChart = null;

            // Handle CSV file upload for forecasting
            document.getElementById('csvFileForecast').addEventListener('change', function(e) {
                const file = e.target.files[0];
                if (file) {
                    const reader = new FileReader();
                    reader.onload = function(e) {
                        const csvData = e.target.result;
                        const rows = csvData.split('\\n').filter(row => row.trim() !== '');
                        const data = [];
                        
                        // Check if CSV has header
                        const firstRow = rows[0].split(',');
                        const hasHeader = isNaN(parseFloat(firstRow[0].trim()));
                        
                        let startIndex = hasHeader ? 1 : 0;
                        
                        for (let i = startIndex; i < rows.length; i++) {
                            const columns = rows[i].split(',');
                            const value = parseFloat(columns[0].trim());
                            if (!isNaN(value)) {
                                data.push(value);
                            }
                        }
                        
                        if (data.length > 0) {
                            document.getElementById('yData').value = data.join(', ');
                            calculateForecast();
                        } else {
                            alert('Tidak ada data numerik yang ditemukan dalam file CSV');
                        }
                    };
                    reader.readAsText(file);
                }
            });

            function calculateForecast() {
                const yDataInput = document.getElementById('yData').value;
                const predictionCount = parseInt(document.getElementById('predictionCount').value);

                const yData = yDataInput.split(',').map(x => parseFloat(x.trim()));
                const xData = Array.from({length: yData.length}, (_, i) => i + 1);

                // Validasi data
                if (yData.some(isNaN)) {
                    alert('Data harus berupa angka!');
                    return;
                }

                // Hitung regresi linear
                const regression = linearRegression(xData, yData);
                const predictions = generatePredictions(regression, xData.length, predictionCount);

                // Update hasil
                updateRegressionResults(regression);
                updateForecastChart(xData, yData, predictions, regression);
                updatePredictionResults(predictions, xData.length);
            }

            function linearRegression(x, y) {
                const n = x.length;
                let sumX = 0, sumY = 0, sumXY = 0, sumXX = 0;

                for (let i = 0; i < n; i++) {
                    sumX += x[i];
                    sumY += y[i];
                    sumXY += x[i] * y[i];
                    sumXX += x[i] * x[i];
                }

                const slope = (n * sumXY - sumX * sumY) / (n * sumXX - sumX * sumX);
                const intercept = (sumY - slope * sumX) / n;

                // Hitung R-squared
                let ssRes = 0, ssTot = 0;
                const yMean = sumY / n;

                for (let i = 0; i < n; i++) {
                    const yPred = slope * x[i] + intercept;
                    ssRes += (y[i] - yPred) ** 2;
                    ssTot += (y[i] - yMean) ** 2;
                }

                const rSquared = 1 - (ssRes / ssTot);

                return { slope, intercept, rSquared };
            }

            function generatePredictions(regression, currentLength, count) {
                const predictions = [];
                for (let i = 1; i <= currentLength + count; i++) {
                    const prediction = regression.slope * i + regression.intercept;
                    predictions.push({
                        period: i,
                        value: prediction,
                        type: i <= currentLength ? 'actual' : 'predicted'
                    });
                }
                return predictions;
            }

            function updateRegressionResults(regression) {
                document.getElementById('regressionResults').innerHTML = `
                    <table class="table table-sm">
                        <tr><td><strong>Slope (Koefisien):</strong></td><td>${regression.slope.toFixed(4)}</td></tr>
                        <tr><td><strong>Intercept:</strong></td><td>${regression.intercept.toFixed(4)}</td></tr>
                        <tr><td><strong>R-squared:</strong></td><td>${regression.rSquared.toFixed(4)}</td></tr>
                        <tr><td><strong>Persamaan:</strong></td><td>y = ${regression.slope.toFixed(4)}x + ${regression.intercept.toFixed(4)}</td></tr>
                    </table>
                    <div class="alert alert-info">
                        <small>
                            <strong>Interpretasi:</strong><br>
                            R-squared ${(regression.rSquared * 100).toFixed(1)}% variasi dalam data dijelaskan oleh model.
                        </small>
                    </div>
                `;
            }

            function updateForecastChart(xData, yData, predictions, regression) {
                const ctx = document.getElementById('forecastChart').getContext('2d');

                // Generate regression line data
                const regressionLine = [];
                for (let i = 1; i <= predictions.length; i++) {
                    regressionLine.push(regression.slope * i + regression.intercept);
                }

                if (forecastChart) forecastChart.destroy();
                forecastChart = new Chart(ctx, {
                    type: 'scatter',
                    data: {
                        datasets: [
                            {
                                label: 'Data Aktual',
                                data: xData.map((x, i) => ({x: x, y: yData[i]})),
                                backgroundColor: 'rgb(102, 126, 234)',
                                borderColor: 'rgb(102, 126, 234)',
                                pointRadius: 6,
                                pointHoverRadius: 8
                            },
                            {
                                label: 'Garis Regresi',
                                data: predictions.map(p => ({x: p.period, y: p.value})),
                                backgroundColor: 'rgba(255, 99, 132, 0.1)',
                                borderColor: 'rgb(255, 99, 132)',
                                borderWidth: 2,
                                pointRadius: 0,
                                fill: true,
                                showLine: true,
                                tension: 0
                            }
                        ]
                    },
                    options: {
                        responsive: true,
                        scales: {
                            y: {
                                beginAtZero: false,
                                grid: {
                                    color: 'rgba(0, 0, 0, 0.1)'
                                },
                                title: {
                                    display: true,
                                    text: 'Nilai'
                                }
                            },
                            x: {
                                grid: {
                                    color: 'rgba(0, 0, 0, 0.1)'
                                },
                                title: {
                                    display: true,
                                    text: 'Periode'
                                }
                            }
                        },
                        plugins: {
                            title: {
                                display: true,
                                text: 'Grafik Regresi Linear dan Prediksi',
                                font: {
                                    size: 16
                                }
                            },
                            tooltip: {
                                callbacks: {
                                    label: function(context) {
                                        const point = context.raw;
                                        return `Periode ${point.x}: ${point.y.toFixed(2)}`;
                                    }
                                }
                            }
                        }
                    }
                });
            }

            function updatePredictionResults(predictions, currentLength) {
                const predictedData = predictions.filter(p => p.type === 'predicted');

                let html = `
                    <p><strong>Prediksi untuk ${predictedData.length} periode berikutnya:</strong></p>
                    <div class="table-responsive">
                        <table class="table table-striped prediction-table">
                            <thead>
                                <tr>
                                    <th>Periode</th>
                                    <th>Nilai Prediksi</th>
                                    <th>Keterangan</th>
                                </tr>
                            </thead>
                            <tbody>
                `;

                predictions.forEach(prediction => {
                    const isPredicted = prediction.type === 'predicted';
                    html += `
                        <tr class="${isPredicted ? 'table-warning' : ''}">
                            <td>${prediction.period}</td>
                            <td>${prediction.value.toFixed(2)}</td>
                            <td>${isPredicted ? '🔮 PREDIKSI' : 'Data Historis'}</td>
                        </tr>
                    `;
                });

                html += '</tbody></table></div>';

                document.getElementById('predictionResults').innerHTML = html;
            }

            // Initialize with sample data
            calculateForecast();
        </script>
    </body>
    </html>
    '''

@app.route('/game')
def game():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Game Statistik - Data Analysis Workshop</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            .navbar {
                background: rgba(0, 0, 0, 0.2) !important;
                backdrop-filter: blur(10px);
            }
            .nav-link {
                border-radius: 10px;
                margin: 0 5px;
                transition: all 0.3s;
            }
            .nav-link:hover, .nav-link.active {
                background: rgba(255, 255, 255, 0.2);
                transform: translateY(-2px);
            }
            .card {
                border: none;
                border-radius: 15px;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
            }
            .card-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-radius: 15px 15px 0 0 !important;
                border: none;
                font-weight: 600;
            }
            .btn {
                border-radius: 10px;
                font-weight: 600;
                transition: all 0.3s;
            }
            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
            }
            .game-option {
                transition: all 0.3s;
                cursor: pointer;
            }
            .game-option:hover {
                background-color: #f8f9fa;
                transform: translateY(-2px);
            }
            .game-option.selected {
                background-color: #e7f1ff;
                border-color: #0d6efd;
            }
            .leaderboard-item {
                transition: all 0.3s;
            }
            .leaderboard-item:hover {
                background-color: #f8f9fa;
            }
            .container {
                padding-top: 20px;
                padding-bottom: 20px;
            }
            h2 {
                color: white;
                font-weight: 700;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            }
            .materi-section {
                background: rgba(255, 255, 255, 0.95);
                border-radius: 15px;
                padding: 25px;
                margin-top: 20px;
            }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark">
            <div class="container">
                <a class="navbar-brand" href="/">
                    📊 Data Analysis Workshop
                </a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Home</a>
                    <a class="nav-link" href="/dashboard">Dashboard</a>
                    <a class="nav-link" href="/forecast">Forecasting</a>
                    <a class="nav-link active" href="/game">Game Statistik</a>
                    <a class="nav-link" href="/report">Laporan</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <h2>Game Edukasi Statistik</h2>
            
            <!-- Materi Pembelajaran -->
            <div class="materi-section">
                <h4 class="mb-4" style="color: #667eea;">📚 Materi Pembelajaran Statistik</h4>
                
                <div class="row">
                    <div class="col-md-6">
                        <div class="card mb-3">
                            <div class="card-header">
                                <h6>📊 Mean (Rata-rata)</h6>
                            </div>
                            <div class="card-body">
                                <p>Mean adalah nilai rata-rata dari sekumpulan data.</p>
                                <p><strong>Rumus:</strong> Mean = (Jumlah semua nilai) / (Banyaknya data)</p>
                                <p><strong>Contoh:</strong> Data: 5, 7, 3, 9, 6<br>Mean = (5+7+3+9+6)/5 = 30/5 = 6</p>
                            </div>
                        </div>
                        
                        <div class="card mb-3">
                            <div class="card-header">
                                <h6>📈 Median (Nilai Tengah)</h6>
                            </div>
                            <div class="card-body">
                                <p>Median adalah nilai tengah dari data yang telah diurutkan.</p>
                                <p><strong>Cara:</strong> Urutkan data → Cari nilai tengah</p>
                                <p><strong>Contoh:</strong> Data: 3, 5, 7, 9, 11<br>Median = 7 (nilai tengah)</p>
                                <p><strong>Contoh data genap:</strong> 3, 5, 7, 9<br>Median = (5+7)/2 = 6</p>
                            </div>
                        </div>
                    </div>
                    
                    <div class="col-md-6">
                        <div class="card mb-3">
                            <div class="card-header">
                                <h6>🎯 Modus (Nilai Paling Sering Muncul)</h6>
                            </div>
                            <div class="card-body">
                                <p>Modus adalah nilai yang paling sering muncul dalam data.</p>
                                <p><strong>Cara:</strong> Hitung frekuensi setiap nilai → Cari yang terbesar</p>
                                <p><strong>Contoh:</strong> Data: 5, 7, 5, 9, 7, 5<br>Modus = 5 (muncul 3 kali)</p>
                                <p><strong>Catatan:</strong> Bisa ada lebih dari satu modus atau tidak ada modus</p>
                            </div>
                        </div>
                        
                        <div class="card mb-3">
                            <div class="card-header">
                                <h6>📏 Range (Jangkauan)</h6>
                            </div>
                            <div class="card-body">
                                <p>Range mengukur sebaran data dengan menghitung selisih nilai terbesar dan terkecil.</p>
                                <p><strong>Rumus:</strong> Range = Nilai maksimum - Nilai minimum</p>
                                <p><strong>Contoh:</strong> Data: 12, 18, 22, 27, 31<br>Range = 31 - 12 = 19</p>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Pilihan Game -->
            <div class="row mt-4">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>🎮 Game Single Player</h5>
                        </div>
                        <div class="card-body">
                            <p>Uji pengetahuan statistik Anda dengan 15 pertanyaan pilihan ganda!</p>
                            <ul>
                                <li>15 pertanyaan tentang statistik dasar</li>
                                <li>Penjelasan untuk setiap jawaban</li>
                                <li>Soal ditampilkan secara acak</li>
                                <li>Skor maksimal: 150 points</li>
                            </ul>
                            <button class="btn btn-primary" onclick="startSinglePlayer()">Mulai Single Player</button>
                        </div>
                    </div>
                </div>
                
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>👥 Game Multiplayer</h5>
                        </div>
                        <div class="card-body">
                            <p>Bermain dengan teman-teman dan lihat siapa yang paling jago statistik!</p>
                            <ul>
                                <li>Bermain dengan 1 bot</li>
                                <li>15 pertanyaan perhitungan statistik</li>
                                <li>Soal ditampilkan secara acak</li>
                                <li>Jawaban dan penjelasan di akhir game</li>
                            </ul>
                            <button class="btn btn-success" onclick="startMultiplayer()">Mulai Multiplayer</button>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Area Game Single Player -->
            <div id="singlePlayerArea" class="mt-4" style="display: none;">
                <div class="card">
                    <div class="card-header d-flex justify-content-between align-items-center">
                        <h5>Game Single Player</h5>
                        <div>
                            <span class="badge bg-primary" id="currentQuestionNumber">Pertanyaan 1/15</span>
                            <span class="badge bg-success ms-2">Skor: <span id="playerScore">0</span></span>
                        </div>
                    </div>
                    <div class="card-body">
                        <div id="questionArea">
                            <h4 id="questionText">Memuat pertanyaan...</h4>
                            <div id="optionsArea" class="mt-3">
                                <!-- Opsi akan diisi oleh JavaScript -->
                            </div>
                        </div>
                        <div id="explanationArea" class="mt-3" style="display: none;">
                            <div class="alert alert-info">
                                <h6>Penjelasan:</h6>
                                <p id="explanationText"></p>
                            </div>
                            <button class="btn btn-primary" onclick="nextQuestion()">Pertanyaan Berikutnya</button>
                        </div>
                    </div>
                </div>
            </div>

            <!-- Area Game Multiplayer -->
            <div id="multiplayerArea" class="mt-4" style="display: none;">
                <div class="card">
                    <div class="card-header">
                        <h5>Game Multiplayer</h5>
                    </div>
                    <div class="card-body">
                        <div id="multiplayerSetup">
                            <div class="mb-3">
                                <label class="form-label">Nama Pemain:</label>
                                <input type="text" class="form-control" id="playerName" placeholder="Masukkan nama Anda">
                            </div>
                            <button class="btn btn-success" onclick="joinMultiplayer()">Gabung Game</button>
                        </div>
                        
                        <div id="multiplayerGame" style="display: none;">
                            <div class="d-flex justify-content-between mb-3">
                                <h6 id="currentMultiplayerQuestion">Memuat pertanyaan...</h6>
                                <span class="badge bg-info" id="multiplayerQuestionNumber">Pertanyaan 1/15</span>
                            </div>
                            
                            <div class="mb-3">
                                <input type="number" class="form-control" id="multiplayerAnswer" placeholder="Masukkan jawaban Anda" step="0.01">
                            </div>
                            <button class="btn btn-primary" onclick="submitMultiplayerAnswer()">Kirim Jawaban</button>
                            
                            <div class="mt-4">
                                <h6>Leaderboard:</h6>
                                <div id="leaderboard">
                                    <!-- Leaderboard akan diisi oleh JavaScript -->
                                </div>
                            </div>
                        </div>
                        
                        <div id="multiplayerResults" style="display: none;">
                            <h5>Hasil Game</h5>
                            <div id="resultsContent">
                                <!-- Hasil akan diisi oleh JavaScript -->
                            </div>
                            <button class="btn btn-primary mt-3" onclick="restartMultiplayer()">Main Lagi</button>
                        </div>
                    </div>
                </div>
            </div>
        </div>

        <script>
            // Data untuk game single player (15 pertanyaan)
            const singlePlayerQuestions = [
                {
                    question: 'Apa yang dimaksud dengan mean dalam statistika?',
                    options: [
                        'Nilai tengah dari data yang diurutkan',
                        'Nilai yang paling sering muncul',
                        'Rata-rata dari sekumpulan data',
                        'Selisih antara nilai terbesar dan terkecil'
                    ],
                    correct: 2,
                    explanation: 'Mean adalah rata-rata dari sekumpulan data, dihitung dengan menjumlahkan semua nilai kemudian dibagi dengan jumlah data.'
                },
                {
                    question: 'Jika data kita adalah [5, 7, 3, 9, 5], berapa mediannya?',
                    options: ['5', '6', '7', '9'],
                    correct: 0,
                    explanation: 'Setelah diurutkan: [3, 5, 5, 7, 9]. Median adalah nilai tengah, yaitu 5.'
                },
                {
                    question: 'Apa yang diukur oleh standar deviasi?',
                    options: [
                        'Rata-rata data',
                        'Nilai tengah data',
                        'Seberapa tersebar data dari mean',
                        'Nilai maksimum data'
                    ],
                    correct: 2,
                    explanation: 'Standar deviasi mengukur seberapa tersebar data dari nilai rata-ratanya.'
                },
                {
                    question: 'Dalam dataset [2, 4, 4, 6, 8], berapa modusnya?',
                    options: ['2', '4', '6', '8'],
                    correct: 1,
                    explanation: 'Modus adalah nilai yang paling sering muncul. Angka 4 muncul dua kali, lebih sering dari yang lain.'
                },
                {
                    question: 'Apa fungsi dari range dalam statistika?',
                    options: [
                        'Mengukur pusat data',
                        'Menunjukkan sebaran data secara keseluruhan',
                        'Menghitung rata-rata',
                        'Mencari nilai tengah'
                    ],
                    correct: 1,
                    explanation: 'Range mengukur sebaran data secara keseluruhan dengan menghitung selisih antara nilai maksimum dan minimum.'
                },
                {
                    question: 'Jika mean dari 5 angka adalah 10, dan 4 angka tersebut adalah 8, 9, 11, 12, berapa angka kelima?',
                    options: ['8', '9', '10', '11'],
                    correct: 2,
                    explanation: 'Total 5 angka = 5 × 10 = 50. Total 4 angka = 8+9+11+12 = 40. Jadi angka kelima = 50-40 = 10.'
                },
                {
                    question: 'Apa perbedaan utama antara populasi dan sampel?',
                    options: [
                        'Populasi lebih kecil dari sampel',
                        'Sampel adalah bagian dari populasi',
                        'Tidak ada perbedaan',
                        'Sampel selalu mewakili seluruh populasi'
                    ],
                    correct: 1,
                    explanation: 'Sampel adalah bagian dari populasi yang dipilih untuk mewakili keseluruhan populasi.'
                },
                {
                    question: 'Manakah yang merupakan ukuran pemusatan data?',
                    options: ['Range', 'Variansi', 'Mean', 'Standar Deviasi'],
                    correct: 2,
                    explanation: 'Mean, median, dan modus adalah ukuran pemusatan data, sedangkan range, variansi, dan standar deviasi adalah ukuran penyebaran.'
                },
                {
                    question: 'Jika semua nilai dalam dataset sama, berapa standar deviasinya?',
                    options: ['0', '1', 'Sama dengan mean', 'Tidak dapat dihitung'],
                    correct: 0,
                    explanation: 'Jika semua nilai sama, tidak ada variasi, sehingga standar deviasi = 0.'
                },
                {
                    question: 'Apa yang dimaksud dengan outlier?',
                    options: [
                        'Nilai rata-rata',
                        'Nilai yang sangat berbeda dari data lainnya',
                        'Nilai tengah',
                        'Nilai yang paling sering muncul'
                    ],
                    correct: 1,
                    explanation: 'Outlier adalah nilai yang sangat berbeda dari data lainnya, bisa jauh lebih besar atau jauh lebih kecil.'
                },
                {
                    question: 'Apa yang dimaksud dengan kuartil pertama (Q1)?',
                    options: [
                        'Nilai tengah dari seluruh data',
                        'Nilai yang membagi 25% data terendah',
                        'Nilai yang membagi 75% data terendah',
                        'Nilai maksimum dalam data'
                    ],
                    correct: 1,
                    explanation: 'Kuartil pertama (Q1) adalah nilai yang membagi 25% data terendah dari 75% data tertinggi.'
                },
                {
                    question: 'Jika variansi dari suatu dataset adalah 16, berapa standar deviasinya?',
                    options: ['2', '4', '8', '16'],
                    correct: 1,
                    explanation: 'Standar deviasi adalah akar kuadrat dari variansi. √16 = 4.'
                },
                {
                    question: 'Apa yang dimaksud dengan distribusi normal?',
                    options: [
                        'Distribusi dengan mean, median, dan modus yang sama',
                        'Distribusi yang miring ke kiri',
                        'Distribusi dengan outlier banyak',
                        'Distribusi yang tidak simetris'
                    ],
                    correct: 0,
                    explanation: 'Distribusi normal adalah distribusi simetris dimana mean, median, dan modus memiliki nilai yang sama.'
                },
                {
                    question: 'Apa fungsi dari histogram?',
                    options: [
                        'Menampilkan trend data over time',
                        'Menunjukkan distribusi frekuensi data',
                        'Membandingkan data kategorikal',
                        'Menampilkan korelasi antara dua variabel'
                    ],
                    correct: 1,
                    explanation: 'Histogram digunakan untuk menunjukkan distribusi frekuensi data dengan mengelompokkan data ke dalam interval-interval.'
                },
                {
                    question: 'Jika data memiliki skewness positif, apa artinya?',
                    options: [
                        'Ekor distribusi memanjang ke kiri',
                        'Ekor distribusi memanjang ke kanan',
                        'Distribusi simetris',
                        'Tidak ada outlier'
                    ],
                    correct: 1,
                    explanation: 'Skewness positif berarti ekor distribusi memanjang ke kanan, dan sebagian besar data terkumpul di sebelah kiri.'
                }
            ];

            // Data untuk game multiplayer (15 pertanyaan)
            const multiplayerQuestions = [
                {
                    question: 'Hitung mean dari: 15, 20, 25, 30, 35',
                    answer: 25,
                    explanation: 'Mean = (15+20+25+30+35)/5 = 125/5 = 25'
                },
                {
                    question: 'Hitung median dari: 12, 18, 22, 27, 31, 40',
                    answer: 24.5,
                    explanation: 'Data terurut: 12, 18, 22, 27, 31, 40. Median = (22+27)/2 = 49/2 = 24.5'
                },
                {
                    question: 'Hitung range dari: 45, 32, 67, 23, 89',
                    answer: 66,
                    explanation: 'Range = Nilai terbesar - Nilai terkecil = 89 - 23 = 66'
                },
                {
                    question: 'Jika mean dari 4 angka adalah 15, dan tiga angka adalah 12, 16, 14, berapa angka keempat?',
                    answer: 18,
                    explanation: 'Total 4 angka = 4 × 15 = 60. Total 3 angka = 12+16+14 = 42. Angka keempat = 60-42 = 18'
                },
                {
                    question: 'Hitung modus dari: 7, 8, 7, 9, 8, 7, 10',
                    answer: 7,
                    explanation: '7 muncul 3 kali, 8 muncul 2 kali, 9 dan 10 muncul 1 kali. Modus = 7'
                },
                {
                    question: 'Hitung mean dari: 5, 10, 15, 20, 25, 30',
                    answer: 17.5,
                    explanation: 'Mean = (5+10+15+20+25+30)/6 = 105/6 = 17.5'
                },
                {
                    question: 'Hitung median dari: 8, 3, 9, 1, 7, 4, 6',
                    answer: 6,
                    explanation: 'Data terurut: 1, 3, 4, 6, 7, 8, 9. Median = 6 (nilai tengah)'
                },
                {
                    question: 'Hitung range dari: 100, 85, 92, 78, 95',
                    answer: 22,
                    explanation: 'Range = 100 - 78 = 22'
                },
                {
                    question: 'Jika mean dari 6 angka adalah 20, dan lima angka adalah 18, 22, 19, 21, 20, berapa angka keenam?',
                    answer: 20,
                    explanation: 'Total 6 angka = 6 × 20 = 120. Total 5 angka = 18+22+19+21+20 = 100. Angka keenam = 120-100 = 20'
                },
                {
                    question: 'Hitung modus dari: 3, 5, 3, 7, 5, 3, 9, 5, 3',
                    answer: 3,
                    explanation: '3 muncul 4 kali, 5 muncul 3 kali, 7 dan 9 muncul 1 kali. Modus = 3'
                },
                {
                    question: 'Hitung mean dari: 2.5, 3.5, 4.5, 5.5, 6.5',
                    answer: 4.5,
                    explanation: 'Mean = (2.5+3.5+4.5+5.5+6.5)/5 = 22.5/5 = 4.5'
                },
                {
                    question: 'Hitung median dari: 11, 15, 19, 23, 27, 31, 35',
                    answer: 23,
                    explanation: 'Data terurut: 11, 15, 19, 23, 27, 31, 35. Median = 23 (nilai tengah)'
                },
                {
                    question: 'Hitung range dari: 45.5, 32.2, 67.8, 23.1, 89.9',
                    answer: 66.8,
                    explanation: 'Range = 89.9 - 23.1 = 66.8'
                },
                {
                    question: 'Jika mean dari 5 angka adalah 12, dan empat angka adalah 10, 11, 13, 14, berapa angka kelima?',
                    answer: 12,
                    explanation: 'Total 5 angka = 5 × 12 = 60. Total 4 angka = 10+11+13+14 = 48. Angka kelima = 60-48 = 12'
                },
                {
                    question: 'Hitung modus dari: 2, 4, 2, 6, 4, 8, 2, 4, 6, 2',
                    answer: 2,
                    explanation: '2 muncul 4 kali, 4 muncul 3 kali, 6 muncul 2 kali, 8 muncul 1 kali. Modus = 2'
                }
            ];

            // Variabel game state
            let currentSinglePlayerQuestion = 0;
            let singlePlayerScore = 0;
            let selectedOption = null;

            let multiplayerState = {
                players: {},
                currentQuestion: 0,
                playerName: '',
                playerId: null,
                hasAnswered: false,
                playerAnswers: [],
                botAnswers: []
            };

            // Fungsi untuk game single player
            function startSinglePlayer() {
                document.getElementById('singlePlayerArea').style.display = 'block';
                document.getElementById('multiplayerArea').style.display = 'none';
                currentSinglePlayerQuestion = 0;
                singlePlayerScore = 0;
                
                // Acak pertanyaan
                shuffleArray(singlePlayerQuestions);
                loadSinglePlayerQuestion();
            }

            function shuffleArray(array) {
                for (let i = array.length - 1; i > 0; i--) {
                    const j = Math.floor(Math.random() * (i + 1));
                    [array[i], array[j]] = [array[j], array[i]];
                }
            }

            function loadSinglePlayerQuestion() {
                if (currentSinglePlayerQuestion >= singlePlayerQuestions.length) {
                    endSinglePlayerGame();
                    return;
                }

                const question = singlePlayerQuestions[currentSinglePlayerQuestion];
                document.getElementById('questionText').textContent = question.question;
                document.getElementById('currentQuestionNumber').textContent = `Pertanyaan ${currentSinglePlayerQuestion + 1}/${singlePlayerQuestions.length}`;
                document.getElementById('playerScore').textContent = singlePlayerScore;

                const optionsArea = document.getElementById('optionsArea');
                optionsArea.innerHTML = '';

                question.options.forEach((option, index) => {
                    const optionElement = document.createElement('div');
                    optionElement.className = 'form-check game-option';
                    optionElement.innerHTML = `
                        <input class="form-check-input" type="radio" name="singlePlayerOption" id="option${index}" value="${index}">
                        <label class="form-check-label" for="option${index}">
                            ${option}
                        </label>
                    `;
                    optionElement.addEventListener('click', () => {
                        selectedOption = index;
                        document.querySelectorAll('.game-option').forEach(opt => opt.classList.remove('selected'));
                        optionElement.classList.add('selected');
                        document.getElementById(`option${index}`).checked = true;
                    });
                    optionsArea.appendChild(optionElement);
                });

                document.getElementById('explanationArea').style.display = 'none';
                document.getElementById('questionArea').style.display = 'block';
            }

            function checkSinglePlayerAnswer() {
                if (selectedOption === null) {
                    alert('Pilih jawaban terlebih dahulu!');
                    return;
                }

                const question = singlePlayerQuestions[currentSinglePlayerQuestion];
                const isCorrect = selectedOption === question.correct;

                if (isCorrect) {
                    singlePlayerScore += 10;
                }

                document.getElementById('explanationText').textContent = question.explanation;
                document.getElementById('explanationArea').style.display = 'block';
                document.getElementById('questionArea').style.display = 'none';
                document.getElementById('playerScore').textContent = singlePlayerScore;
            }

            function nextQuestion() {
                currentSinglePlayerQuestion++;
                selectedOption = null;
                loadSinglePlayerQuestion();
            }

            function endSinglePlayerGame() {
                document.getElementById('questionArea').innerHTML = `
                    <div class="text-center">
                        <h4>Game Selesai!</h4>
                        <p>Skor akhir Anda: <strong>${singlePlayerScore}</strong> dari 150</p>
                        <div class="alert ${singlePlayerScore >= 105 ? 'alert-success' : singlePlayerScore >= 75 ? 'alert-warning' : 'alert-danger'}">
                            ${singlePlayerScore >= 105 ? '🎉 Excellent! Anda sangat menguasai statistik!' : 
                              singlePlayerScore >= 75 ? '👍 Bagus! Anda memahami dasar-dasar statistik.' : 
                              '📚 Perlu belajar lebih lanjut tentang statistik.'}
                        </div>
                        <button class="btn btn-primary" onclick="startSinglePlayer()">Main Lagi</button>
                    </div>
                `;
                document.getElementById('explanationArea').style.display = 'none';
            }

            // Fungsi untuk game multiplayer
            function startMultiplayer() {
                document.getElementById('multiplayerArea').style.display = 'block';
                document.getElementById('singlePlayerArea').style.display = 'none';
                document.getElementById('multiplayerSetup').style.display = 'block';
                document.getElementById('multiplayerGame').style.display = 'none';
                document.getElementById('multiplayerResults').style.display = 'none';

                // Reset state multiplayer
                multiplayerState = {
                    players: {},
                    currentQuestion: 0,
                    playerName: '',
                    playerId: null,
                    hasAnswered: false,
                    playerAnswers: [],
                    botAnswers: []
                };

                // Acak pertanyaan
                shuffleArray(multiplayerQuestions);
            }

            function joinMultiplayer() {
                const playerName = document.getElementById('playerName').value.trim();
                if (!playerName) {
                    alert('Masukkan nama Anda terlebih dahulu!');
                    return;
                }

                multiplayerState.playerName = playerName;
                multiplayerState.playerId = 'player_' + Date.now();

                // Tambahkan pemain ke game
                multiplayerState.players[multiplayerState.playerId] = {
                    name: playerName,
                    score: 0
                };

                // Tambahkan 1 bot
                multiplayerState.players['bot1'] = {
                    name: 'Bot 1',
                    score: 0
                };

                document.getElementById('multiplayerSetup').style.display = 'none';
                document.getElementById('multiplayerGame').style.display = 'block';

                loadMultiplayerQuestion();
                updateLeaderboard();
            }

            function loadMultiplayerQuestion() {
                if (multiplayerState.currentQuestion >= multiplayerQuestions.length) {
                    endMultiplayerGame();
                    return;
                }

                const question = multiplayerQuestions[multiplayerState.currentQuestion];
                document.getElementById('currentMultiplayerQuestion').textContent = question.question;
                document.getElementById('multiplayerQuestionNumber').textContent = `Pertanyaan ${multiplayerState.currentQuestion + 1}/${multiplayerQuestions.length}`;
                document.getElementById('multiplayerAnswer').value = '';
                multiplayerState.hasAnswered = false;
            }

            function submitMultiplayerAnswer() {
                if (multiplayerState.hasAnswered) {
                    alert('Anda sudah mengirim jawaban untuk pertanyaan ini!');
                    return;
                }

                const answer = document.getElementById('multiplayerAnswer').value.trim();
                if (!answer) {
                    alert('Masukkan jawaban terlebih dahulu!');
                    return;
                }

                multiplayerState.hasAnswered = true;

                // Simpan jawaban pemain
                multiplayerState.playerAnswers.push({
                    question: multiplayerQuestions[multiplayerState.currentQuestion].question,
                    playerAnswer: parseFloat(answer),
                    correctAnswer: multiplayerQuestions[multiplayerState.currentQuestion].answer,
                    explanation: multiplayerQuestions[multiplayerState.currentQuestion].explanation
                });

                // Bot menjawab dengan kemungkinan benar 70%
                const currentQuestion = multiplayerQuestions[multiplayerState.currentQuestion];
                const botCorrect = Math.random() < 0.7;
                const botAnswer = botCorrect ? currentQuestion.answer : 
                    currentQuestion.answer + (Math.random() * 10 - 5); // Jawaban acak

                multiplayerState.botAnswers.push({
                    question: currentQuestion.question,
                    botAnswer: botAnswer,
                    correctAnswer: currentQuestion.answer,
                    isCorrect: botCorrect
                });

                // Evaluasi jawaban
                evaluateMultiplayerAnswers();

                multiplayerState.currentQuestion++;
                
                if (multiplayerState.currentQuestion < multiplayerQuestions.length) {
                    loadMultiplayerQuestion();
                    updateLeaderboard();
                } else {
                    endMultiplayerGame();
                }
            }

            function evaluateMultiplayerAnswers() {
                const currentQuestion = multiplayerQuestions[multiplayerState.currentQuestion];
                const playerAnswer = parseFloat(document.getElementById('multiplayerAnswer').value);

                // Evaluasi jawaban pemain
                if (Math.abs(playerAnswer - currentQuestion.answer) < 0.01) {
                    multiplayerState.players[multiplayerState.playerId].score += 20;
                }

                // Evaluasi jawaban bot
                const botAnswer = multiplayerState.botAnswers[multiplayerState.botAnswers.length - 1];
                if (botAnswer.isCorrect) {
                    multiplayerState.players['bot1'].score += 20;
                }
            }

            function updateLeaderboard() {
                const leaderboard = document.getElementById('leaderboard');
                leaderboard.innerHTML = '';

                // Urutkan pemain berdasarkan skor
                const sortedPlayers = Object.entries(multiplayerState.players)
                    .sort((a, b) => b[1].score - a[1].score);

                sortedPlayers.forEach(([id, player], index) => {
                    const playerElement = document.createElement('div');
                    playerElement.className = `leaderboard-item p-2 ${id === multiplayerState.playerId ? 'bg-light' : ''}`;
                    playerElement.innerHTML = `
                        <div class="d-flex justify-content-between">
                            <span>${index + 1}. ${player.name} ${id === multiplayerState.playerId ? '(Anda)' : ''}</span>
                            <span class="badge bg-primary">${player.score}</span>
                        </div>
                    `;
                    leaderboard.appendChild(playerElement);
                });
            }

            function endMultiplayerGame() {
                document.getElementById('multiplayerGame').style.display = 'none';
                document.getElementById('multiplayerResults').style.display = 'block';

                let resultsHTML = `
                    <div class="alert alert-info">
                        <h6>Leaderboard Akhir:</h6>
                        <div id="finalLeaderboard" class="mb-3"></div>
                    </div>
                    <h6>Detail Jawaban:</h6>
                `;

                // Tampilkan detail jawaban
                multiplayerState.playerAnswers.forEach((answer, index) => {
                    const isCorrect = Math.abs(answer.playerAnswer - answer.correctAnswer) < 0.01;
                    const botAnswer = multiplayerState.botAnswers[index];
                    
                    resultsHTML += `
                        <div class="card mb-2">
                            <div class="card-body">
                                <h6>Pertanyaan ${index + 1}: ${answer.question}</h6>
                                <p><strong>Jawaban Anda:</strong> ${answer.playerAnswer} 
                                <span class="badge ${isCorrect ? 'bg-success' : 'bg-danger'}">${isCorrect ? 'Benar' : 'Salah'}</span></p>
                                <p><strong>Jawaban Bot:</strong> ${botAnswer.botAnswer.toFixed(2)} 
                                <span class="badge ${botAnswer.isCorrect ? 'bg-success' : 'bg-danger'}">${botAnswer.isCorrect ? 'Benar' : 'Salah'}</span></p>
                                <p><strong>Jawaban Benar:</strong> ${answer.correctAnswer}</p>
                                <p><strong>Penjelasan:</strong> ${answer.explanation}</p>
                            </div>
                        </div>
                    `;
                });

                document.getElementById('resultsContent').innerHTML = resultsHTML;
                updateLeaderboard();
                document.getElementById('leaderboard').id = 'finalLeaderboard';
            }

            function restartMultiplayer() {
                startMultiplayer();
            }

            // Event listener untuk single player
            document.addEventListener('DOMContentLoaded', function() {
                document.getElementById('optionsArea').addEventListener('click', function(e) {
                    if (e.target.type === 'radio') {
                        checkSinglePlayerAnswer();
                    }
                });
            });
        </script>
    </body>
    </html>
    '''

@app.route('/report')
def report():
    return '''
    <!DOCTYPE html>
    <html>
    <head>
        <title>Laporan - Data Analysis Workshop</title>
        <link href="https://cdn.jsdelivr.net/npm/bootstrap@5.1.3/dist/css/bootstrap.min.css" rel="stylesheet">
        <style>
            body {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            }
            .navbar {
                background: rgba(0, 0, 0, 0.2) !important;
                backdrop-filter: blur(10px);
            }
            .nav-link {
                border-radius: 10px;
                margin: 0 5px;
                transition: all 0.3s;
            }
            .nav-link:hover, .nav-link.active {
                background: rgba(255, 255, 255, 0.2);
                transform: translateY(-2px);
            }
            .card {
                border: none;
                border-radius: 15px;
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.1);
                background: rgba(255, 255, 255, 0.95);
                backdrop-filter: blur(10px);
            }
            .card-header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border-radius: 15px 15px 0 0 !important;
                border: none;
                font-weight: 600;
            }
            .btn {
                border-radius: 10px;
                font-weight: 600;
                transition: all 0.3s;
            }
            .btn:hover {
                transform: translateY(-2px);
                box-shadow: 0 5px 15px rgba(0, 0, 0, 0.2);
            }
            .report-section { 
                border-left: 4px solid #667eea; 
                padding-left: 15px; 
                margin-bottom: 20px; 
            }
            @media print {
                .no-print { display: none; }
                .container { max-width: 100% !important; }
                body { background: white !important; }
            }
            .container {
                padding-top: 20px;
                padding-bottom: 20px;
            }
            h2 {
                color: white;
                font-weight: 700;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.3);
            }
        </style>
    </head>
    <body>
        <nav class="navbar navbar-expand-lg navbar-dark no-print">
            <div class="container">
                <a class="navbar-brand" href="/">
                    📊 Data Analysis Workshop
                </a>
                <div class="navbar-nav">
                    <a class="nav-link" href="/">Home</a>
                    <a class="nav-link" href="/dashboard">Dashboard</a>
                    <a class="nav-link" href="/forecast">Forecasting</a>
                    <a class="nav-link" href="/game">Game Statistik</a>
                    <a class="nav-link active" href="/report">Laporan</a>
                </div>
            </div>
        </nav>

        <div class="container mt-4">
            <div class="d-flex justify-content-between align-items-center mb-4 no-print">
                <h2>Generator Laporan Analisis Data</h2>
                <button class="btn btn-success" onclick="generateReport()">Generate Laporan</button>
            </div>

            <div class="row no-print">
                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Data untuk Laporan</h5>
                        </div>
                        <div class="card-body">
                            <form id="reportForm">
                                <div class="mb-3">
                                    <label class="form-label">Judul Laporan:</label>
                                    <input type="text" class="form-control" id="reportTitle" value="Laporan Analisis Data Sederhana">
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Data Numerik:</label>
                                    <input type="text" class="form-control" id="reportData"
                                           placeholder="Contoh: 10,15,20,25,30,35,40" value="10,15,20,25,30,35,40">
                                </div>
                                <div class="mb-3">
                                    <label class="form-label">Deskripsi Analisis:</label>
                                    <textarea class="form-control" id="reportDescription" rows="3">
Analisis ini dilakukan untuk memahami pola dan karakteristik data yang diberikan. Metode statistik deskriptif digunakan untuk memberikan gambaran umum tentang distribusi data.
                                    </textarea>
                                </div>
                            </form>
                        </div>
                    </div>
                </div>

                <div class="col-md-6">
                    <div class="card">
                        <div class="card-header">
                            <h5>Template Laporan</h5>
                        </div>
                        <div class="card-body">
                            <div class="form-check">
                                <input class="form-check-input" type="radio" name="reportTemplate" id="templateBasic" checked>
                                <label class="form-check-label" for="templateBasic">
                                    Laporan Dasar (Statistik Deskriptif)
                                </label>
                            </div>
                            <div class="form-check">
                                <input class="form-check-input" type="radio" name="reportTemplate" id="templateAdvanced">
                                <label class="form-check-label" for="templateAdvanced">
                                    Laporan Lengkap (Statistik + Forecasting)
                                </label>
                            </div>
                            <div class="form-check">
                                <input class="form-check-input" type="radio" name="reportTemplate" id="templateCustom">
                                <label class="form-check-label" for="templateCustom">
                                    Laporan Kustom
                                </label>
                            </div>

                            <hr>
                            <div class="alert alert-info">
                                <small>
                                    <strong>Fitur Laporan:</strong><br>
                                    • Statistik deskriptif lengkap<br>
                                    • Visualisasi data<br>
                                    • Analisis trend<br>
                                    • Rekomendasi berdasarkan data
                                </small>
                            </div>
                        </div>
                    </div>
                </div>
            </div>

            <div id="reportOutput" class="mt-4">
                <!-- Laporan akan di-generate di sini -->
                <div class="alert alert-info">
                    Klik "Generate Laporan" untuk membuat laporan analisis data
                </div>
            </div>
        </div>

        <script>
            function generateReport() {
                const title = document.getElementById('reportTitle').value;
                const dataInput = document.getElementById('reportData').value;
                const description = document.getElementById('reportDescription').value;

                const data = dataInput.split(',').map(x => parseFloat(x.trim()));

                if (data.some(isNaN)) {
                    alert('Data harus berupa angka!');
                    return;
                }

                // Hitung statistik
                const stats = calculateStatistics(data);
                const currentDate = new Date().toLocaleDateString('id-ID');

                // Generate laporan
                let reportHTML = `
                    <div class="card">
                        <div class="card-header" style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white;">
                            <h3 class="mb-0">${title}</h3>
                            <small>Generated on: ${currentDate}</small>
                        </div>
                        <div class="card-body">
                            <div class="row mb-4">
                                <div class="col-md-12">
                                    <div class="report-section">
                                        <h5>📋 Deskripsi Analisis</h5>
                                        <p>${description}</p>
                                    </div>
                                </div>
                            </div>

                            <div class="row mb-4">
                                <div class="col-md-6">
                                    <div class="report-section">
                                        <h5>📊 Data Summary</h5>
                                        <table class="table table-sm">
                                            <tr><td><strong>Jumlah Data:</strong></td><td>${stats.count}</td></tr>
                                            <tr><td><strong>Total:</strong></td><td>${stats.total.toFixed(2)}</td></tr>
                                            <tr><td><strong>Rata-rata:</strong></td><td>${stats.mean.toFixed(2)}</td></tr>
                                            <tr><td><strong>Median:</strong></td><td>${stats.median.toFixed(2)}</td></tr>
                                            <tr><td><strong>Modus:</strong></td><td>${stats.mode}</td></tr>
                                        </table>
                                    </div>
                                </div>
                                <div class="col-md-6">
                                    <div class="report-section">
                                        <h5>📈 Variasi Data</h5>
                                        <table class="table table-sm">
                                            <tr><td><strong>Range:</strong></td><td>${stats.range.toFixed(2)}</td></tr>
                                            <tr><td><strong>Std Deviasi:</strong></td><td>${stats.stdDev.toFixed(2)}</td></tr>
                                            <tr><td><strong>Variansi:</strong></td><td>${stats.variance.toFixed(2)}</td></tr>
                                            <tr><td><strong>Min:</strong></td><td>${stats.min.toFixed(2)}</td></tr>
                                            <tr><td><strong>Max:</strong></td><td>${stats.max.toFixed(2)}</td></tr>
                                        </table>
                                    </div>
                                </div>
                            </div>

                            <div class="row mb-4">
                                <div class="col-md-12">
                                    <div class="report-section">
                                        <h5>🔍 Detail Data Points</h5>
                                        <div class="table-responsive">
                                            <table class="table table-striped table-sm">
                                                <thead>
                                                    <tr>
                                                        <th>#</th>
                                                        <th>Nilai</th>
                                                        <th>Deviasi dari Mean</th>
                                                        <th>Z-Score</th>
                                                    </tr>
                                                </thead>
                                                <tbody>
                `;

                // Tambahkan baris data
                data.forEach((value, index) => {
                    const deviation = (value - stats.mean).toFixed(2);
                    const zScore = stats.stdDev !== 0 ? ((value - stats.mean) / stats.stdDev).toFixed(2) : '0.00';
                    reportHTML += `
                        <tr>
                            <td>${index + 1}</td>
                            <td>${value.toFixed(2)}</td>
                            <td>${deviation}</td>
                            <td>${zScore}</td>
                        </tr>
                    `;
                });

                reportHTML += `
                                                </tbody>
                                            </table>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            <div class="row">
                                <div class="col-md-12">
                                    <div class="report-section">
                                        <h5>💡 Interpretasi & Rekomendasi</h5>
                                        <div class="alert alert-warning">
                                            <h6>Interpretasi Statistik:</h6>
                                            <ul>
                                                <li>Data memiliki rata-rata ${stats.mean.toFixed(2)} dengan standar deviasi ${stats.stdDev.toFixed(2)}</li>
                                                <li>${stats.stdDev > stats.mean * 0.5 ? 'Variasi data cukup tinggi' : 'Variasi data relatif rendah'}</li>
                                                <li>${stats.mean > stats.median ? 'Distribusi miring ke kanan' : stats.mean < stats.median ? 'Distribusi miring ke kiri' : 'Distribusi simetris'}</li>
                                            </ul>
                                        </div>
                                        <div class="alert alert-success">
                                            <h6>Rekomendasi Analisis Lanjutan:</h6>
                                            <ul>
                                                <li>Lakukan uji normalitas untuk pemodelan lebih lanjut</li>
                                                <li>Pertimbangkan analisis time series jika data berurutan waktu</li>
                                                <li>Gunakan visualisasi histogram untuk memahami distribusi</li>
                                            </ul>
                                        </div>
                                    </div>
                                </div>
                            </div>

                            <div class="row mt-4 no-print">
                                <div class="col-md-12 text-center">
                                    <button class="btn btn-primary me-2" onclick="window.print()">🖨️ Print Laporan</button>
                                </div>
                            </div>
                        </div>
                    </div>
                `;

                document.getElementById('reportOutput').innerHTML = reportHTML;
            }

            function calculateStatistics(data) {
                const mean = data.reduce((a, b) => a + b, 0) / data.length;
                const sorted = [...data].sort((a, b) => a - b);
                const median = sorted.length % 2 === 0 ?
                    (sorted[sorted.length/2 - 1] + sorted[sorted.length/2]) / 2 :
                    sorted[Math.floor(sorted.length/2)];

                // Mode
                const frequency = {};
                data.forEach(num => frequency[num] = (frequency[num] || 0) + 1);
                const maxFreq = Math.max(...Object.values(frequency));
                const modes = Object.keys(frequency).filter(num => frequency[num] === maxFreq);
                const mode = modes.length === data.length ? 'Tidak ada modus' : modes.join(', ');

                // Standard deviation
                const variance = data.reduce((sq, n) => sq + Math.pow(n - mean, 2), 0) / data.length;
                const stdDev = Math.sqrt(variance);

                return {
                    count: data.length,
                    total: data.reduce((a, b) => a + b, 0),
                    mean: mean,
                    median: median,
                    mode: mode,
                    range: Math.max(...data) - Math.min(...data),
                    stdDev: stdDev,
                    variance: variance,
                    min: Math.min(...data),
                    max: Math.max(...data)
                };
            }
        </script>
    </body>
    </html>
    '''

if __name__ == '__main__':
    print("Data Analysis Workshop - Kelompok 13")
    print("Anggota:")
    print("1. Rizqi Malihatus Zahra Ramadhani - 240210101073")
    print("2. Adelia Nazwa Taruna - 240210101121")
    print("3. Umi Toriqotul Hidayah - 240210101047")
    print("\nStarting server...")
    print("Server berjalan di http://localhost:5000")
    print("\nAplikasi sudah berjalan! Buka link di atas di browser.")
    
    app.run(host='0.0.0.0', port=5000, debug=True)