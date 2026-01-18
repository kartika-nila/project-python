# Импортируем FastAPI для создания веб-сервера
from fastapi import FastAPI, HTTPException
# Импортируем BaseModel для создания моделей данных с валидацией
from pydantic import BaseModel
# Импортируем List для указания типа данных "список строк"
from typing import List
# Импортируем numpy для математических операций с массивами
import numpy as np
# Импортируем TfidfVectorizer для преобразования текста в TF-IDF матрицу
from sklearn.feature_extraction.text import TfidfVectorizer
# Импортируем TruncatedSVD для LSA (скрытого семантического анализа)
from sklearn.decomposition import TruncatedSVD
# Импортируем CountVectorizer для создания матрицы "мешок слов"
from sklearn.feature_extraction.text import CountVectorizer

# Импортируем razdel - лучшую библиотеку для токенизации русского текста
from razdel import tokenize as razdel_tokenize
# Импортируем pymorphy3 - библиотеку для морфологического анализа русского языка
from pymorphy3 import MorphAnalyzer

# Создаем экземпляр FastAPI приложения с названием
app = FastAPI(title="NLP Сервер для русского языка")

# добавляем явное указание кодировки
@app.middleware("http")
async def fix_encoding(request, call_next):
    # Получаем ответ от следующего обработчика
    response = await call_next(request)
    # Получаем текущий Content-Type (если есть)
    content_type = response.headers.get("content-type", "").lower()
    # 1. Если это JSON - добавляем charset=utf-8
    if "application/json" in content_type:
        response.headers["content-type"] = "application/json; charset=utf-8"
    # 2. Если это HTML - добавляем charset=utf-8 (для Swagger)
    elif "text/html" in content_type:
        response.headers["content-type"] = "text/html; charset=utf-8"
    # 3. Если это plain text - добавляем charset=utf-8
    elif "text/plain" in content_type:
        response.headers["content-type"] = "text/plain; charset=utf-8"
    # Возвращаем исправленный ответ
    return response

# Создаем экземпляр морфологического анализатора для русского языка
morph = MorphAnalyzer()

# Определяем модель данных для входящих запросов
class TextRequest(BaseModel):
    # Поле texts должно содержать список строк (текстов)
    texts: List[str]

# Обработчик GET запроса по корневому пути "/"
@app.get("/")
# Асинхронная функция для главной страницы
async def home():
    # Возвращаем информацию о сервере и доступных методах
    return {
        "message": "NLP сервер для русского языка",
        "методы": [
            "POST /tf-idf - TF-IDF анализ текстов",
            "POST /bag-of-words - Мешок слов (частотный анализ)",
            "POST /lsa - LSA (скрытый семантический анализ)", 
            "POST /word2vec - Word2Vec (упрощенная реализация)",
            "POST /text_nltk/tokenize - Токенизация (разбивка текста на слова)",
            "POST /text_nltk/stem - Стемминг (приведение слов к основе)",
            "POST /text_nltk/lemmatize - Лемматизация (приведение слов к начальной форме)",
            "POST /text_nltk/pos - Части речи (морфологический анализ)",
            "POST /text_nltk/ner - Распознавание именованных сущностей"
        ]
    }

# Функция для определения части речи по тегу pymorphy3
def get_pos_description(tag):
    # Словарь соответствия тегов и их описаний
    pos_dict = {
        'NOUN': 'существительное',
        'ADJF': 'прилагательное',
        'ADJS': 'прилагательное (краткое)',
        'VERB': 'глагол',
        'INFN': 'инфинитив',
        'PRTF': 'причастие',
        'PRTS': 'причастие (краткое)',
        'GRND': 'деепричастие',
        'NUMR': 'числительное',
        'ADVB': 'наречие',
        'NPRO': 'местоимение',
        'PRED': 'предикатив',
        'PREP': 'предлог',
        'CONJ': 'союз',
        'PRCL': 'частица',
        'INTJ': 'междометие'
    }
    # Возвращаем описание или "неизвестно", если тег не найден
    return pos_dict.get(str(tag), "неизвестно")

# Обработчик POST запроса для TF-IDF анализа
@app.post("/tf-idf")
# Асинхронная функция для вычисления TF-IDF
async def tf_idf(request: TextRequest):
    # Проверяем, есть ли тексты для обработки
    if not request.texts:
        # Если текстов нет, возвращаем ошибку 400
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    # Блок try для отлова возможных ошибок
    try:
        # 1. Разбиваем каждый текст на слова (приводим к нижнему регистру и делим по пробелам)
        docs_words = [text.lower().split() for text in request.texts]
        
        # 2. Находим все уникальные слова во всех документах
        all_words = set()  # Используем множество для хранения уникальных слов
        for words in docs_words:
            all_words.update(words)  # Добавляем слова из текущего документа в множество
        
        # Преобразуем множество в отсортированный список
        vocab = sorted(list(all_words))
        # Создаем словарь: слово -> индекс (для быстрого доступа)
        word_to_idx = {word: i for i, word in enumerate(vocab)}
        
        # 3. Создаем матрицу TF (Term Frequency)
        # Матрица размером: количество документов × количество уникальных слов
        tf_matrix = np.zeros((len(docs_words), len(vocab)))
        # Заполняем матрицу
        for i, words in enumerate(docs_words):
            for word in words:
                if word in word_to_idx:
                    # Увеличиваем счетчик слова в текущем документе
                    tf_matrix[i, word_to_idx[word]] += 1
            # Нормализуем: делим каждое значение на количество слов в документе
            if len(words) > 0:
                tf_matrix[i] = tf_matrix[i] / len(words)
        
        # 4. Считаем IDF (Inverse Document Frequency)
        # Подсчитываем в скольких документах встречается каждое слово
        docs_with_word = np.sum(tf_matrix > 0, axis=0)
        # Формула IDF: log(общее_число_документов / (число_документов_со_словом + маленькое_число)) + 1
        idf = np.log(len(docs_words) / (docs_with_word + 0.0001)) + 1
        
        # 5. Вычисляем TF-IDF = TF × IDF (поэлементное умножение)
        tfidf = tf_matrix * idf
        
        # Возвращаем результат
        return {
            "словарь": vocab,  # Список всех уникальных слов
            "матрица_tfidf": tfidf.tolist(),  # TF-IDF матрица (преобразованная в список)
            "размер": list(tfidf.shape)  # Размеры матрицы [документы × слова]
        }
    except Exception as e:
        # Если произошла ошибка, возвращаем ошибку 500 с описанием
        raise HTTPException(status_code=500, detail=f"Ошибка TF-IDF: {str(e)}")

# Обработчик POST запроса для Bag-of-Words
@app.post("/bag-of-words")
# Асинхронная функция для вычисления Bag-of-Words
async def bag_of_words(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    try:
        # Разбиваем тексты на слова
        docs_words = [text.lower().split() for text in request.texts]
        
        # Находим все уникальные слова
        all_words = set()
        for words in docs_words:
            all_words.update(words)
        
        # Сортируем слова по алфавиту
        vocab = sorted(list(all_words))
        # Создаем словарь слово->индекс
        word_to_idx = {word: i for i, word in enumerate(vocab)}
        
        # Создаем матрицу Bag-of-Words (целые числа)
        bow_matrix = np.zeros((len(docs_words), len(vocab)), dtype=int)
        # Заполняем матрицу
        for i, words in enumerate(docs_words):
            for word in words:
                if word in word_to_idx:
                    # Увеличиваем счетчик слова (без нормализации)
                    bow_matrix[i, word_to_idx[word]] += 1
        
        return {
            "словарь": vocab,
            "матрица_bow": bow_matrix.tolist(),
            "размер": list(bow_matrix.shape)
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка Bag-of-Words: {str(e)}")

# Обработчик POST запроса для LSA анализа
@app.post("/lsa")
# Асинхронная функция для LSA (Latent Semantic Analysis)
async def lsa(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    try:
        # 1. Создаем TF-IDF матрицу с помощью sklearn
        # Ограничиваем максимальное количество признаков 50 для простоты
        vectorizer = TfidfVectorizer(max_features=50)
        # Обучаем векторизатор и преобразуем тексты в матрицу
        tfidf_matrix = vectorizer.fit_transform(request.texts)
        
        # 2. Определяем количество компонентов для LSA
        # Берем минимум из: 5, (число_документов - 1), число_признаков
        n_components = min(5, len(request.texts) - 1, tfidf_matrix.shape[1])
        # Если получилось меньше 1, устанавливаем 1
        if n_components < 1:
            n_components = 1
        
        # 3. Создаем SVD (Singular Value Decomposition) объект
        svd = TruncatedSVD(n_components=n_components)
        # Применяем SVD к TF-IDF матрице
        lsa_matrix = svd.fit_transform(tfidf_matrix)
        
        return {
            "матрица_lsa": lsa_matrix.tolist(),  # LSA матрица
            "объяснённая_дисперсия": svd.explained_variance_ratio_.tolist(),  # Дисперсия
            "размер": list(lsa_matrix.shape)  # Размер матрицы
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка LSA: {str(e)}")

# Обработчик POST запроса для Word2Vec (упрощенная версия)
@app.post("/word2vec")
# Асинхронная функция для Word2Vec
async def word2vec(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    try:
        # Упрощенная реализация через CountVectorizer (вместо настоящего Word2Vec)
        vectorizer = CountVectorizer(max_features=50)
        # Преобразуем тексты в матрицу частот слов
        vectors = vectorizer.fit_transform(request.texts)
        
        return {
            "словарь": vectorizer.get_feature_names_out().tolist(),  # Список слов
            "векторы": vectors.toarray().tolist(),  # Векторы документов
            "размер": list(vectors.shape)  # Размер матрицы
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка Word2Vec: {str(e)}")

# ========== NLTK МЕТОДЫ (по ТЗ) ==========

# Обработчик POST запроса для токенизации текста
@app.post("/text_nltk/tokenize")
# Асинхронная функция для токенизации
async def tokenize_russian(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    try:
        results = []  # Список для хранения результатов
        for text in request.texts:
            # Используем razdel для токенизации русского текста
            # razdel_tokenize возвращает итератор токенов
            tokens = [token.text for token in razdel_tokenize(text)]
            
            # Собираем результат для текущего текста
            results.append({
                "текст": text[:100] + ("..." if len(text) > 100 else ""),  # Первые 100 символов
                "слова": tokens,  # Список токенов (слов и знаков препинания)
                "количество_слов": len(tokens),  # Общее количество токенов
                "библиотека": "razdel"  # Используемая библиотека
            })
        
        return {"результаты": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка токенизации: {str(e)}")

# Обработчик POST запроса для стемминга
@app.post("/text_nltk/stem")
# Асинхронная функция для стемминга
async def stem_russian(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    try:
        results = []
        for text in request.texts:
            # Токенизируем текст
            tokens = [token.text for token in razdel_tokenize(text)]
            stems = []  # Список для стеммированных слов
            
            # Для каждого токена применяем стемминг
            for token in tokens:
                # Анализируем слово с помощью pymorphy3
                parsed = morph.parse(token)[0]  # Берем первый (наиболее вероятный) разбор
                # Используем нормальную форму как основу слова
                stems.append(parsed.normal_form)
            
            results.append({
                "исходные_слова": tokens,  # Исходные слова
                "стеммированные_слова": stems,  # Стеммированные слова
                "библиотека": "pymorphy3"  # Используемая библиотека
            })
        
        return {"результаты": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка стемминга: {str(e)}")

# Обработчик POST запроса для лемматизации
@app.post("/text_nltk/lemmatize")
# Асинхронная функция для лемматизации
async def lemmatize_russian(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    try:
        results = []
        for text in request.texts:
            # Токенизируем текст
            tokens = [token.text for token in razdel_tokenize(text)]
            lemmas = []  # Список для лемматизированных слов
            
            # Для каждого токена применяем лемматизацию
            for token in tokens:
                # Анализируем слово с помощью pymorphy3
                parsed = morph.parse(token)[0]
                # Добавляем нормальную форму (лемму) слова
                lemmas.append(parsed.normal_form)
            
            results.append({
                "исходные_слова": tokens,  # Исходные слова
                "лемматизированные_слова": lemmas,  # Лемматизированные слова
                "библиотека": "pymorphy3"  # Используемая библиотека
            })
        
        return {"результаты": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка лемматизации: {str(e)}")

# Обработчик POST запроса для определения частей речи
@app.post("/text_nltk/pos")
# Асинхронная функция для POS tagging
async def pos_russian(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    try:
        results = []
        for text in request.texts:
            # Токенизируем текст
            tokens = [token.text for token in razdel_tokenize(text)]
            pos_tags = []  # Список для частей речи
            
            # Для каждого токена определяем часть речи
            for token in tokens:
                # Анализируем слово с помощью pymorphy3
                parsed = morph.parse(token)[0]
                tag = parsed.tag  # Получаем тег морфологического разбора
                
                # Собираем информацию о части речи
                pos_tags.append({
                    "слово": token,  # Исходное слово
                    "часть_речи": get_pos_description(tag.POS),  # Часть речи (читаемый формат)
                    "падеж": str(tag.case) if tag.case else "неизвестно",  # Падеж
                    "число": str(tag.number) if tag.number else "неизвестно",  # Число
                    "род": str(tag.gender) if tag.gender else "неизвестно",  # Род
                    "время": str(tag.tense) if tag.tense else "неизвестно",  # Время (для глаголов)
                    "нормальная_форма": parsed.normal_form  # Начальная форма слова
                })
            
            results.append({
                "текст": text[:100] + ("..." if len(text) > 100 else ""),
                "части_речи": pos_tags  # Список частей речи для всех слов
            })
        
        return {"результаты": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка POS-разметки: {str(e)}")

# Обработчик POST запроса для распознавания именованных сущностей
@app.post("/text_nltk/ner")
# Асинхронная функция для NER
async def ner_russian(request: TextRequest):
    if not request.texts:
        raise HTTPException(status_code=400, detail="Нет текстов для обработки")
    
    try:
        results = []
        for text in request.texts:
            # Токенизируем текст
            tokens = [token.text for token in razdel_tokenize(text)]
            entities = []  # Список для найденных сущностей
            
            # Простой алгоритм для распознавания русских именованных сущностей
            for i, token in enumerate(tokens):
                token_lower = token.lower()  # Приводим к нижнему регистру для сравнения
                entity_type = None  # Тип сущности (пока неизвестен)
                
                # 1. Проверяем, является ли слово именем человека
                if token.istitle() and len(token) > 1:  # Слово с заглавной буквы
                    # Проверяем распространенные русские фамилии и имена
                    russian_names = ['достоевск', 'толст', 'пушк', 'лермонт', 'булгак', 
                                    'тургенев', 'гоголь', 'чехов', 'пастернак', 'солженицын']
                    if any(name in token_lower for name in russian_names):
                        entity_type = "PERSON"
                    # Если слово с заглавной буквы и не в начале предложения
                    elif i > 0 and tokens[i-1] not in ['.', '!', '?', ';', ':']:
                        entity_type = "PERSON"
                
                # 2. Проверяем, является ли слово датой (годом)
                elif token.isdigit() and len(token) == 4 and 1000 <= int(token) <= 2100:
                    entity_type = "DATE"
                
                # 3. Проверяем, является ли слово географическим названием
                elif token_lower in ['санкт-петербург', 'петербург', 'москва', 'россия', 
                                   'кавказ', 'ершалаим', 'сибирь', 'урал', 'волга']:
                    entity_type = "LOCATION"
                
                # 4. Проверяем, является ли слово названием произведения
                elif token_lower in ['преступление', 'наказание', 'анна', 'каренина', 
                                   'мастер', 'маргарита', 'тихий', 'дон', 'герой', 
                                   'обломов', 'идиот', 'братья', 'карамазовы']:
                    entity_type = "WORK"
                
                # 5. Проверяем, является ли слово организацией
                elif token_lower in ['ссср', 'царь', 'император', 'правительство', 'дума']:
                    entity_type = "ORGANIZATION"
                
                # Если найден тип сущности, добавляем в список
                if entity_type:
                    entities.append({
                        "сущность": token,  # Сама сущность
                        "тип": entity_type,  # Тип сущности
                        "позиция": i  # Позиция в тексте
                    })
            
            results.append({
                "текст": text[:100] + ("..." if len(text) > 100 else ""),
                "сущности": entities,  # Найденные сущности
                "всего_сущностей": len(entities)  # Количество найденных сущностей
            })
        
        return {"результаты": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка NER: {str(e)}")

# Точка входа для запуска приложения
if __name__ == "__main__":
    import uvicorn  # Импортируем uvicorn для запуска сервера
    
    # Выводим информацию о запуске
    print("=" * 60)
    print("NLP сервер для русского языка запускается...")
    print("Используемые библиотеки: razdel, pymorphy3")
    print("Доступно 9 методов обработки текста")
    print("Сервер доступен по адресу: http://localhost:8000")
    print("Документация API: http://localhost:8000/docs")
    print("=" * 60)
    
    # Запускаем сервер
    try:
        # Uvicorn - ASGI сервер для FastAPI
        uvicorn.run(
            app,           # Приложение FastAPI
            host="0.0.0.0",  # Хост (0.0.0.0 означает "все интерфейсы")
            port=8000,       # Порт для подключения
            log_level="info" # Уровень логирования
        )
    except Exception as e:
        # Если произошла ошибка при запуске
        print(f"Ошибка запуска сервера: {e}")