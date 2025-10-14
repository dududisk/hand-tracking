import cv2
import mediapipe as mp
import numpy as np

class HandTracker:
    def __init__(self, mode=False, max_hands=2, detection_confidence=0.5, tracking_confidence=0.5):
        """
        Inicializa o detector de mãos
        
        Parâmetros:
        - mode: Modo estático (False) ou dinâmico (True)
        - max_hands: Número máximo de mãos a detectar
        - detection_confidence: Confiança mínima para detecção
        - tracking_confidence: Confiança mínima para rastreamento
        """
        self.mode = mode
        self.max_hands = max_hands
        self.detection_confidence = detection_confidence
        self.tracking_confidence = tracking_confidence
        
        # Inicializa MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=self.mode,
            max_num_hands=self.max_hands,
            min_detection_confidence=self.detection_confidence,
            min_tracking_confidence=self.tracking_confidence
        )
        
        # Utilitários para desenho
        self.mp_draw = mp.solutions.drawing_utils
        self.drawing_spec = self.mp_draw.DrawingSpec(thickness=2, circle_radius=2)
        
    def find_hands(self, img, draw=True):
        """
        Detecta mãos na imagem
        
        Parâmetros:
        - img: Imagem de entrada (BGR)
        - draw: Se True, desenha os landmarks
        
        Retorna:
        - img: Imagem com landmarks desenhados (se draw=True)
        - results: Resultados da detecção
        """
        # Converte BGR para RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # Processa a imagem
        self.results = self.hands.process(img_rgb)
        
        # Desenha os landmarks se detectados
        if self.results.multi_hand_landmarks and draw:
            for hand_landmarks in self.results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(
                    img, 
                    hand_landmarks, 
                    self.mp_hands.HAND_CONNECTIONS,
                    self.drawing_spec,
                    self.drawing_spec
                )
        
        return img, self.results
    
    def get_hand_position(self, img, hand_number=0, draw=True):
        """
        Obtém as posições dos landmarks de uma mão específica
        
        Parâmetros:
        - img: Imagem de entrada
        - hand_number: Índice da mão (0 para primeira mão detectada)
        - draw: Se True, desenha pontos específicos
        
        Retorna:
        - landmarks_list: Lista de coordenadas dos landmarks
        - bbox: Bounding box da mão (x, y, w, h)
        """
        landmarks_list = []
        bbox = []
        
        if self.results.multi_hand_landmarks:
            # Seleciona a mão específica
            hand = self.results.multi_hand_landmarks[hand_number]
            
            # Obtém dimensões da imagem
            h, w, c = img.shape
            
            # Extrai coordenadas de cada landmark
            for id, landmark in enumerate(hand.landmark):
                cx, cy = int(landmark.x * w), int(landmark.y * h)
                landmarks_list.append([id, cx, cy])
                
                # Desenha pontos específicos se solicitado
                if draw and id in [4, 8, 12, 16, 20]:  # Pontas dos dedos
                    cv2.circle(img, (cx, cy), 10, (255, 0, 255), cv2.FILLED)
            
            # Calcula bounding box
            x_min = min([lm[1] for lm in landmarks_list])
            x_max = max([lm[1] for lm in landmarks_list])
            y_min = min([lm[2] for lm in landmarks_list])
            y_max = max([lm[2] for lm in landmarks_list])
            
            bbox = [x_min, y_min, x_max - x_min, y_max - y_min]
            
            # Desenha bounding box
            if draw:
                cv2.rectangle(img, (x_min, y_min), (x_max, y_max), (0, 255, 0), 2)
        
        return landmarks_list, bbox
    
    def count_fingers(self, landmarks_list):
        """
        Conta quantos dedos estão levantados
        
        Parâmetros:
        - landmarks_list: Lista de landmarks da mão
        
        Retorna:
        - fingers: Lista com estado de cada dedo [polegar, indicador, médio, anelar, mínimo]
        - count: Número total de dedos levantados
        """
        fingers = []
        
        if len(landmarks_list) != 0:
            # Polegar - compara ponta com base
            if landmarks_list[4][1] < landmarks_list[3][1]:
                fingers.append(1)
            else:
                fingers.append(0)
            
            # Outros dedos - compara ponta com base
            for tip_id in [8, 12, 16, 20]:
                if landmarks_list[tip_id][2] < landmarks_list[tip_id-2][2]:
                    fingers.append(1)
                else:
                    fingers.append(0)
        
        return fingers, sum(fingers)

def main():
    """
    Função principal para executar o hand tracking
    """
    # Inicializa webcam
    cap = cv2.VideoCapture(0)
    
    # Cria o tracker de mãos
    tracker = HandTracker()
    
    while True:
        # Captura frame da webcam
        success, img = cap.read()
        if not success:
            break
        
        # Espelha a imagem horizontalmente
        img = cv2.flip(img, 1)
        
        # Detecta mãos
        img, results = tracker.find_hands(img)
        
        # Obtém posições e conta dedos se mãos detectadas
        if results.multi_hand_landmarks:
            landmarks_list, bbox = tracker.get_hand_position(img)
            fingers, count = tracker.count_fingers(landmarks_list)
            
            # Exibe contagem de dedos na tela
            cv2.putText(img, f'Dedos: {count}', (10, 70), 
                       cv2.FONT_HERSHEY_PLAIN, 3, (255, 0, 0), 3)
            
            # Exibe quais dedos estão levantados
            finger_names = ['Polegar', 'Indicador', 'Medio', 'Anelar', 'Minimo']
            for i, (name, is_up) in enumerate(zip(finger_names, fingers)):
                status = "UP" if is_up else "DOWN"
                cv2.putText(img, f'{name}: {status}', (10, 120 + i*30), 
                           cv2.FONT_HERSHEY_PLAIN, 1.5, (0, 255, 0), 2)
        
        # Exibe instruções
        cv2.putText(img, 'Pressione Q para sair', (10, 30), 
                   cv2.FONT_HERSHEY_PLAIN, 2, (0, 0, 255), 2)
        
        # Mostra a imagem
        cv2.imshow("Hand Tracking", img)
        
        # Sai do loop se pressionar 'q'
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Libera recursos
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()