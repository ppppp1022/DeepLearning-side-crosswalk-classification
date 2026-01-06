from flask import Flask, render_template, jsonify, request
import runSidewalkModel
import runCrosswalkModel
import threading
import time
app = Flask(__name__)
# 전역 변수로 처리 상태 관리
processing_status = {
    'sidewalk': False,
    'crosswalk': False
}
@app.route('/')
def index():
    return render_template('index.html')
@app.route('/run_sidewalk', methods=['POST'])
def run_sidewalk():
    try:
        processing_status['sidewalk'] = True

        # 위치 정보 받기
        location_data = request.get_json()
        location = location_data.get('location') if location_data else None

        # 모델 실행 (위치 정보 전달)
        result_image, has_obstacle = runSidewalkModel.runModel(location)
        processing_status['sidewalk'] = False

        # 안전 상태에 따른 메시지
        if has_obstacle:
            safety_message = '장애물 감지'
            marker_color = 'red'
        else:
            safety_message = '안전한 경로'
            marker_color = 'blue'

        response_data = {
            'success': True, 
            'image': result_image,
            'message': f'보도 모델이 성공적으로 실행되었습니다 🚶‍♂️ {safety_message}',
            'has_obstacle': has_obstacle,
            'marker_color': marker_color,
            'safety_status': 'danger' if has_obstacle else 'safe'
        }

        if location:
            response_data['location'] = location
            print(f"분석 위치: 위도 {location['lat']}, 경도 {location['lng']}")
            print(f"장애물 탐지: {'있음' if has_obstacle else '없음'}")

        return jsonify(response_data)
    except Exception as e:
        processing_status['sidewalk'] = False
        return jsonify({
            'success': False, 
            'error': str(e),
            'message': '보도 모델 실행 중 오류가 발생했습니다'
        }), 500
@app.route('/run_crosswalk', methods=['POST'])
def run_crosswalk():
    try:
        processing_status['crosswalk'] = True

        # 위치 정보 받기
        location_data = request.get_json()
        location = location_data.get('location') if location_data else None

        result_image = runCrosswalkModel.runModel()
        processing_status['crosswalk'] = False

        response_data = {
            'success': True, 
            'image': result_image,
            'message': '횡단보도 모델이 성공적으로 실행되었습니다',
            'marker_color': 'green'  # 횡단보도는 초록색으로 표시
        }

        if location:
            response_data['location'] = location
            print(f"횡단보도 분석 위치: 위도 {location['lat']}, 경도 {location['lng']}")

        return jsonify(response_data)
    except Exception as e:
        processing_status['crosswalk'] = False
        return jsonify({
            'success': False, 
            'error': str(e),
            'message': '횡단보도 모델 실행 중 오류가 발생했습니다'
        }), 500
@app.route('/status')
def get_status():
    return jsonify(processing_status)
@app.route('/analysis_history')
def get_history():
    """분석 기록 조회 API"""
    try:
        history = runSidewalkModel.get_analysis_history()
        return jsonify({
            'success': True,
            'history': history
        })
    except Exception as e:
        return jsonify({
            'success': False,
            'error': str(e)
        })
    
if __name__ == '__main__':
    print("AI Model Runner 서버가 시작됩니다...")
    print("위치 기반 보도 안전 분석 시스템")
    print("파란점: 안전한 경로")
    print("빨간점: 장애물 감지됨")
    print("초록점: 횡단보도")
    app.run(port=5050, debug=True)
