import cv2
import mediapipe as mp
import time

last_number = -1
last_time = time.time()

letters = {
    1: 'a',
    2: 'b',
    3: 'c',
    4: 'd',
    5: 'e',
    6: 'f',
    7: 'g',
    8: 'h',
    9: 'i',
    10: 'j',
    11: 'k',
    12: 'l',
    13: 'm',
    14: 'n',
    15: 'o',
    16: 'p',
    17: 'q',
    18: 'r',
    19: 's',
    20: 't',
    21: 'u',
    22: 'v',
    23: 'w',
    24: 'x',
    25: 'y',
    26: 'z',
    27: ' ',
    28: '\n',
    29: '<CONFIRM>',
    30: '<DELETE>'
}

def process_character(total, file, current_string):
    # print(f"Current string: {current_string}" )
    if(total < 1 or total > 30): # invalid input
        total = 0
    elif total == 29:
        file.write(current_string + ' ')
        file.flush() 
        print(f"Added '{current_string}' to file")
        current_string = ""
        total = 0
    elif total == 30:
        current_string = current_string[:-1]
        print(f"Current string: {current_string}")
        total = 0
    else:
        current_string += letters[total]
        total = 0
        print(f"Current string: {current_string}")
    return total, current_string

def store_total(total, file, last_number, last_time, current_text):
    # print('here')
    if(total != last_number):
        # print('here1')
        last_number = total
        last_time = time.time()
    elif(time.time() - last_time <= 0.5):
        # print("here2")
        return last_number, last_time, current_text
    else:
        # print('here3')
        # file.write(f"{total} ")
        # file.flush()
        # print(total)
        current_text = current_text * 10 + total 
        last_number = -1
        last_time = time.time()
        print(current_text)
    return last_number, last_time, current_text

def calculate_hand_value(hand_landmarks, mp_handedness):
    value = 0
    if hand_landmarks.landmark[20].y < hand_landmarks.landmark[18].y:
        value += 1
    if hand_landmarks.landmark[8].y < hand_landmarks.landmark[6].y:
        value += 1
    if hand_landmarks.landmark[12].y < hand_landmarks.landmark[10].y:
        value += 1
    if hand_landmarks.landmark[16].y < hand_landmarks.landmark[14].y:
        value += 1
    if mp_handedness == 'Right':
        if hand_landmarks.landmark[4].x < hand_landmarks.landmark[3].x:
            value += 1
    else:
        if hand_landmarks.landmark[3].x < hand_landmarks.landmark[4].x:
            value += 1
    return value

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
    
file = open('hand-gestures.txt', 'a')
file.write('\n')
file.flush()

cap = cv2.VideoCapture(0)

hands = mp_hands.Hands(static_image_mode=False, max_num_hands = 2, min_detection_confidence=0.5, min_tracking_confidence=0.5)

hand_values = {'Left': -1, 'Right': -1}
hands_last_seen = {'Left': time.time(), 'Right': time.time()}
missing_threshold = 0.5 # seconds

hands_total = 0 # initialize first
current_text = 0 # ensures that there hasn't been any hand input yet
current_string = "" 
received_input = False

while True:
    ret, frame = cap.read()
    if not ret: 
        break

    frame = cv2.flip(frame, 1)

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(rgb)

    if results.multi_hand_landmarks: 
        received_input = True
        for i, hand_landmarks in enumerate(results.multi_hand_landmarks):
            mp_handedness = results.multi_handedness[i].classification[0].label
            hand_values[mp_handedness] = calculate_hand_value(hand_landmarks, mp_handedness)
            hands_last_seen[mp_handedness] = time.time()
            total = lambda d: sum(v for v in d.values() if v > 0)
            hands_total = total(hand_values)
            # print(hands_total)
            # # print(mp_handedness)
            # print(hand_values)
            last_number, last_time, current_text = store_total(hands_total, file, last_number, last_time, current_text)
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)
            for i, landmark in enumerate(hand_landmarks.landmark):
                x, y = int(landmark.x * frame.shape[1]), int(landmark.y * frame.shape[0])
                cv2.putText(frame, str(i), (x,y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        for hand in hand_values: # one hand is present on screen and the other is not
            if(time.time() - hands_last_seen[hand] > missing_threshold):
                hand_values[hand] = -1
    else: # neither hand is present on screen
        hand_values = {key: -1 for key in hand_values}
        if(received_input):
            current_text, current_string = process_character(current_text, file, current_string)
    
    cv2.imshow("Webcam + Hands", frame)

    # exit w/ q

    if cv2.waitKey(1) & 0xFF == ord('q'):
        file.close()
        break

cap.release()
cv2.destroyAllWindows()