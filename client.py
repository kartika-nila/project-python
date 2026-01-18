# Импортируем библиотеку requests для отправки HTTP запросов
import requests
# Импортируем библиотеку json для работы с JSON форматом
import json
# Импортируем библиотеку time для измерения времени выполнения запросов
import time
# Импортируем библиотеку os для работы с файловой системой
import os

# Выводим заголовок программы
print("NLP КЛИЕНТ ДЛЯ ТЕСТИРОВАНИЯ ВСЕХ МЕТОДОВ")

# 1. Читаем тексты из файла
try:
    # Открываем файл texts.txt для чтения с кодировкой UTF-8
    with open("texts.txt", "r", encoding="utf-8") as f:
        # Читаем все строки, удаляем пробелы по краям и отбрасываем пустые строки
        texts = [line.strip() for line in f if line.strip()]
    # Выводим информацию о прочитанных текстах
    print(f"Прочитано текстов из файла: {len(texts)}")
    print(f"Примеры: {texts[:2]}")
except FileNotFoundError:
    # Если файл не найден, используем тестовые тексты
    print("Файл texts.txt не найден, использую тестовые тексты")
    texts = [
        "Машинное обучение - это область искусственного интеллекта.",
        "Python популярный язык программирования для анализа данных.",
        "Нейронные сети используются для распознавания изображений."
    ]

# 2. Проверяем сервер
print("\nПроверяю соединение с сервером...")
try:
    # Отправляем GET запрос на главную страницу сервера
    response = requests.get("http://localhost:8000/", timeout=3)
    # Выводим информацию о статусе сервера
    print(f"Сервер работает! Статус: {response.status_code}")
    # Показываем первые 3 доступных метода из ответа сервера
    print(f"Доступные методы: {response.json()['методы'][:3]}...")
except requests.exceptions.ConnectionError:
    # Если не удалось подключиться к серверу
    print("Сервер не отвечает на http://localhost:8000")
    print("Запустите сервер: python server.py")
    exit(1)  # Завершаем программу с кодом ошибки 1
except Exception as e:
    # Обрабатываем другие ошибки подключения
    print(f"Ошибка подключения: {e}")
    exit(1)  # Завершаем программу с кодом ошибки 1

# Создаем папку для результатов
results_dir = "results"  # Название папки для сохранения результатов
# Создаем папку, если она не существует (exist_ok=True предотвращает ошибку если папка уже есть)
os.makedirs(results_dir, exist_ok=True)
print(f"\nРезультаты будут сохранены в папку: {results_dir}/")

# Функция для тестирования эндпоинтов
def test_endpoint(endpoint, name, data=None, sample_only=False):
    """Тестирует указанный эндпоинт API сервера"""
    # Выводим разделитель и информацию о тестируемом методе
    print(f"\n{'-'*50}")
    print(f"Тестирую: {name}")
    print(f"Эндпоинт: POST /{endpoint}")
    
    try:
        # Подготавливаем данные для отправки
        if data is None:
            if sample_only:
                # Для NLTK методов берем только первый текст (для наглядности)
                test_texts = [texts[0]] if texts else ["Тестовый текст"]
            else:
                # Для остальных методов берем первые 3 текста
                test_texts = texts[:3] if len(texts) >= 3 else texts
            # Формируем данные в формате JSON
            data = {"texts": test_texts}
        
        # Выводим информацию о тестовых данных
        print(f"Тестовых текстов: {len(data['texts'])}")
        # Если текстов мало, показываем их начало
        if len(data['texts']) <= 2:
            for i, text in enumerate(data['texts']):
                print(f"Текст {i+1}: {text[:50]}...")
        
        # Засекаем время начала запроса
        start_time = time.time()
        # Отправляем POST запрос на сервер
        response = requests.post(
            f"http://localhost:8000/{endpoint}",  # URL эндпоинта
            json=data,  # Данные в формате JSON
            timeout=15  # Таймаут 15 секунд (чтобы не ждать вечно)
        )
        # Вычисляем время выполнения запроса
        elapsed = time.time() - start_time
        
        # Обрабатываем ответ сервера
        if response.status_code == 200:
            # Если успешный ответ (200 OK)
            result = response.json()  # Парсим JSON ответ
            print(f"УСПЕХ! Время: {elapsed:.2f} сек")
            
            # Сохраняем результат в файл
            # Заменяем символы "/" на "_" в имени файла
            filename = f"{results_dir}/result_{endpoint.replace('/', '_')}.json"
            with open(filename, "w", encoding="utf-8") as f:
                # Сохраняем JSON с отступами и поддержкой Unicode
                json.dump(result, f, indent=2, ensure_ascii=False)
            print(f"Результат сохранен: {filename}")
            
            # Показываем краткую информацию о результате
            if "размер" in result:
                print(f"Размер матрицы: {result['размер']}")
            elif "результаты" in result:
                print(f"Обработано текстов: {len(result['результаты'])}")
                # Показываем пример для первого текста
                if result['результаты']:
                    first_result = result['результаты'][0]
                    if 'слова' in first_result:
                        print(f"Пример токенов: {first_result['слова'][:5]}...")
                    elif 'лемматизированные_слова' in first_result:
                        print(f"Пример лемм: {first_result['лемматизированные_слова'][:5]}...")
                    elif 'сущности' in first_result:
                        entities = first_result['сущности']
                        if entities:
                            print(f"Найдено сущностей: {len(entities)}")
                            print(f"Пример: {entities[0]}")
            
            # Для матричных методов показываем размерность
            if "матрица_tfidf" in result:
                matrix = result["матрица_tfidf"]
                print(f"Матрица TF-IDF: {len(matrix)}x{len(matrix[0]) if matrix else 0}")
            elif "матрица_bow" in result:
                matrix = result["матрица_bow"]
                print(f"Матрица Bag-of-Words: {len(matrix)}x{len(matrix[0]) if matrix else 0}")
                
            return True  # Возвращаем успех
            
        else:
            # Если сервер вернул ошибку
            print(f"ОШИБКА {response.status_code}: {response.text[:100]}")
            return False  # Возвращаем неудачу
            
    except requests.exceptions.Timeout:
        # Если запрос занял слишком много времени
        print(f"ТАЙМАУТ: Запрос занял слишком много времени")
        return False
    except Exception as e:
        # Обрабатываем любые другие ошибки
        print(f"ОШИБКА: {e}")
        return False

# 3. Тестируем все основные методы
print("НАЧИНАЮ ТЕСТИРОВАНИЕ ВСЕХ МЕТОДОВ")

# Основные NLP методы (математические методы)
main_methods = [
    ("tf-idf", "TF-IDF анализ (numpy реализация)"),
    ("bag-of-words", "Bag-of-Words (numpy реализация)"),
    ("lsa", "LSA анализ (sklearn)"),
    ("word2vec", "Word2Vec (упрощенная реализация)"),
]

# Счетчик успешных тестов
success_count = 0
# Тестируем каждый основной метод
for endpoint, name in main_methods:
    if test_endpoint(endpoint, name):
        success_count += 1  # Увеличиваем счетчик при успехе

# Методы для русского языка (NLTK методы по ТЗ)
print("ТЕСТИРУЮ NLTK МЕТОДЫ ДЛЯ РУССКОГО ЯЗЫКА (1 текст для наглядности)")

# Список NLTK методов для тестирования
nltk_methods = [
    ("text_nltk/tokenize", "Токенизация русского текста"),
    ("text_nltk/stem", "Стемминг русского текста"),
    ("text_nltk/lemmatize", "Лемматизация русского текста"),
    ("text_nltk/pos", "Определение частей речи (POS tagging)"),
    ("text_nltk/ner", "Распознавание именованных сущностей (NER)"),
]

# Тестируем каждый NLTK метод
for endpoint, name in nltk_methods:
    if test_endpoint(endpoint, name, sample_only=True):
        success_count += 1  # Увеличиваем счетчик при успехе

# 4. Итоговая статистика
print("\nИТОГОВАЯ СТАТИСТИКА")
# Считаем общее количество методов
total_methods = len(main_methods) + len(nltk_methods)
print(f"Успешно выполнено: {success_count} из {total_methods} методов")
print(f"Результаты сохранены в папке: {results_dir}/")
print(f"Сервер доступен по адресу: http://localhost:8000")
print(f"Документация API: http://localhost:8000/docs")

print("\nТЕСТИРОВАНИЕ ЗАВЕРШЕНО!")

# 5. Дополнительная информация и советы
print("\nСОВЕТЫ:")
print("Для просмотра результатов откройте JSON файлы в папке results/")
print("Для интерактивного тестирования используйте Swagger UI: http://localhost:8000/docs")
print("Для проверки работы сервера: curl -X GET http://localhost:8000/")

# 6. Быстрая проверка здоровья сервера
print("\nБыстрая проверка здоровья сервера...")
try:
    # Отправляем быстрый запрос для проверки что сервер еще работает
    health_response = requests.get("http://localhost:8000/", timeout=2)
    if health_response.status_code == 200:
        print("Сервер работает стабильно")
    else:
        print("Сервер отвечает, но с ошибкой")
except:
    # Если сервер перестал отвечать
    print("Сервер перестал отвечать")