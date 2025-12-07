import asyncio
import json
import pandas as pd
import numpy as np
import io
import matplotlib.pyplot as plt
from datetime import datetime
from aiogram import Bot, Dispatcher, types
from aiogram.filters import Command
from aiogram.types import InlineKeyboardMarkup, InlineKeyboardButton, ReplyKeyboardMarkup, KeyboardButton
from aiogram.utils.keyboard import InlineKeyboardBuilder
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

# ========== КОНФИГУРАЦИЯ ==========
API_TOKEN = '8593505326:AAFNPxPuNL259CJgRj_p3yIXhehNPcB8N80'  # Замените на свой токен
bot = Bot(token=API_TOKEN)
dp = Dispatcher()

# Загрузка средних профилей
with open('average_profiles_correct.json', 'r', encoding='utf-8') as f:
    avg_profiles = json.load(f)

# Загрузка основных данных из JSON
print("📂 Загружаю данные из processed_final_data.json...")
try:
    with open('processed_final_data.json', 'r', encoding='utf-8') as f:
        data = json.load(f)
        df_processed = pd.DataFrame(data)
    print(f"✅ Данные загружены: {len(df_processed)} записей")
except FileNotFoundError:
    print("❌ Файл processed_final_data.json не найден!")
    print("Убедитесь что файл в той же папке.")
    exit()
except Exception as e:
    print(f"❌ Ошибка загрузки: {e}")
    exit()

# ========== ОПРЕДЕЛЕНИЯ ПОЛЕЙ ==========
BINARY_FIELDS = [
    'activities', 'books', 'career', 'games', 'interests',
    'military', 'movies', 'music', 'quotes', 'relation_partner',
    'tv', 'site', 'schools', 'relatives', 'about_status',
    'has_mobile', 'has_photo', 'university_name', 'city_filled', 'is_closed_binary'
]

NUMERIC_FIELDS = [
    'followers_count', 'count', 'age', 'filled_fields',
    'social_activity_score', 'graduation_mode',
    'counters_followers', 'counters_photos', 'counters_groups',
    'counters_audios', 'counters_videos'
]

CATEGORICAL_FIELDS = ['education_status', 'relation']

# Словарь для переводов
FIELD_TRANSLATIONS = {
    'activities': 'Указаны активности',
    'books': 'Указаны книги',
    'career': 'Указана карьера',
    'games': 'Указаны игры',
    'interests': 'Указаны интересы',
    'military': 'Указана служба',
    'movies': 'Указаны фильмы',
    'music': 'Указана музыка',
    'quotes': 'Указаны цитаты',
    'relation_partner': 'Указан партнер',
    'tv': 'Указаны ТВ-шоу',
    'site': 'Указан сайт',
    'schools': 'Указана школа',
    'relatives': 'Указаны родственники',
    'about_status': 'Указано "О себе"',
    'has_mobile': 'Указан мобильный',
    'has_photo': 'Есть фото профиля',
    'university_name': 'Указан университет',
    'city_filled': 'Указан город',
    'is_closed_binary': 'Профиль закрыт',
    'followers_count': 'Количество подписчиков',
    'count': 'Количество друзей',
    'age': 'Возраст',
    'filled_fields': 'Заполненные поля',
    'social_activity_score': 'Соц. активность',
    'graduation_mode': 'Год окончания',
    'counters_followers': 'Число подписчиков',
    'counters_photos': 'Число фотографий',
    'counters_groups': 'Число групп',
    'counters_audios': 'Число аудиозаписей',
    'counters_videos': 'Число видеозаписей',
    'education_status': 'Образование',
    'relation': 'Отношения',
    'sex': 'Пол',
    'city': 'Город',
    'first_name': 'Имя',
    'last_name': 'Фамилия'
}

def translate_field_name(field_name):
    """Переводит название поля на русский"""
    return FIELD_TRANSLATIONS.get(field_name, field_name.replace('_', ' ').title())

def translate_value(field_name, value):
    """Переводит значение поля"""
    if pd.isna(value) or value is None or value == '':
        return 'Не указано'
    
    if field_name == 'sex':
        return {1: 'Женский', 2: 'Мужской'}.get(value, 'Не указан')
    
    if field_name == 'relation':
        return {0: 'Не указано', 1: 'Одинок', 2: 'В отношениях'}.get(value, str(value))
    
    if field_name in BINARY_FIELDS:
        if isinstance(value, (int, float)):
            return 'Да' if value > 0 else 'Нет'
    
    if isinstance(value, (int, float)):
        if field_name in ['followers_count', 'count'] and value > 1000:
            return f"{value/1000:.1f}K" if value < 1000000 else f"{value/1000000:.1f}M"
        return f"{value:.0f}" if value == int(value) else f"{value:.2f}"
    
    return str(value)

# ========== ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ ==========
def create_comparison_table_image(df_comparison):
    """Создает изображение таблицы сравнения"""
    fig, ax = plt.subplots(figsize=(14, len(df_comparison)*0.5))
    ax.axis('tight')
    ax.axis('off')
    
    table = ax.table(cellText=df_comparison.values,
                     colLabels=df_comparison.columns,
                     cellLoc='left',
                     loc='center',
                     colColours=['#4CAF50']*len(df_comparison.columns))
    
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 2)
    
    # Окрашиваем строки попеременно
    for i in range(len(df_comparison)):
        for j in range(len(df_comparison.columns)):
            cell = table[(i+1, j)]
            if i % 2 == 0:
                cell.set_facecolor('#f0f0f0')
            else:
                cell.set_facecolor('#ffffff')
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf

def create_similarity_chart(similarity_score, profile_label):
    """Создает диаграмму метрики удаленности"""
    fig, ax = plt.subplots(figsize=(8, 8))
    
    sizes = [similarity_score, 100 - similarity_score]
    colors = ['#4CAF50', '#FFC107']
    labels = [f'Схожесть\n{similarity_score:.1f}%', f'Отличие\n{100-similarity_score:.1f}%']
    explode = (0.05, 0)
    
    wedges, texts, autotexts = ax.pie(sizes, colors=colors, labels=labels, 
                                       autopct='', startangle=90, explode=explode,
                                       textprops={'fontsize': 14, 'weight': 'bold'})
    
    # Интерпретация
    if similarity_score >= 80:
        interpretation = f"очень похож"
    elif similarity_score >= 60:
        interpretation = f"похож"
    elif similarity_score >= 40:
        interpretation = f"умеренно отличается"
    else:
        interpretation = f"сильно отличается"
    
    ax.set_title(f'Метрика удаленности от среднего профиля', 
                 fontsize=16, fontweight='bold', pad=20)
    
    buf = io.BytesIO()
    plt.savefig(buf, format='png', bbox_inches='tight', dpi=150)
    plt.close(fig)
    buf.seek(0)
    return buf

# ========== ФУНКЦИЯ ИЗВЛЕЧЕНИЯ COUNTERS ==========
def extract_counters_metrics(counters_value):
    """Извлекает метрики из counters"""
    try:
        if pd.isna(counters_value):
            return {key: 0 for key in ['followers', 'photos', 'groups', 'audios', 'videos']}
        
        if isinstance(counters_value, str):
            counters_str = counters_value.strip()
            if counters_str.startswith('{') and counters_str.endswith('}'):
                try:
                    counters_dict = json.loads(counters_str.replace("'", '"'))
                except:
                    return {key: 0 for key in ['followers', 'photos', 'groups', 'audios', 'videos']}
            else:
                return {key: 0 for key in ['followers', 'photos', 'groups', 'audios', 'videos']}
        elif isinstance(counters_value, dict):
            counters_dict = counters_value
        else:
            return {key: 0 for key in ['followers', 'photos', 'groups', 'audios', 'videos']}
        
        return {
            'followers': int(counters_dict.get('followers', 0)),
            'photos': int(counters_dict.get('photos', 0)),
            'groups': int(counters_dict.get('groups', 0)),
            'audios': int(counters_dict.get('audios', 0)),
            'videos': int(counters_dict.get('videos', 0))
        }
    except:
        return {key: 0 for key in ['followers', 'photos', 'groups', 'audios', 'videos']}

# ========== ОСНОВНАЯ ФУНКЦИЯ АНАЛИЗА ==========
async def analyze_profile_full(user_id_input, df_processed):
    """Полный анализ профиля (как в черновике)"""
    # 1. ПОИСК ПРОФИЛЯ
    user_profile = None
    for idx, row in df_processed.iterrows():
        if str(row.get('id', '')) == str(user_id_input):
            user_profile = row.to_dict()
            break
    
    if user_profile is None:
        return None, "❌ Профиль не найден"
    
    # 2. ОПРЕДЕЛЯЕМ ПОЛ
    user_sex = user_profile.get('sex')
    if user_sex == 1:
        avg_stats = avg_profiles["female"]
        avg_profile_label = "средней женщины"
        sex_text = "👩 Женский"
    elif user_sex == 2:
        avg_stats = avg_profiles["male"]
        avg_profile_label = "среднего мужчины"
        sex_text = "👨 Мужской"
    else:
        avg_stats = avg_profiles["male"]
        avg_profile_label = "средним профилем"
        sex_text = "❓ Пол не указан"
    
    # 3. ПРЕОБРАЗОВАНИЕ ПОЛЕЙ ПОЛЬЗОВАТЕЛЯ
    processed_values = {}
    all_avg_fields = list(avg_stats.keys())
    
    for field in all_avg_fields:
        original_field = field
        
        if field == 'city_filled':
            original_field = 'city'
            if original_field in user_profile:
                val = user_profile[original_field]
                processed_values[field] = 1 if pd.notna(val) and str(val).strip() not in ['', '0'] else 0
            else:
                processed_values[field] = 0
                
        elif field == 'is_closed_binary':
            original_field = 'is_closed'
            if original_field in user_profile:
                val = user_profile[original_field]
                processed_values[field] = 1 if str(val).lower() in ['true', '1', 'да', 'yes'] else 0
            else:
                processed_values[field] = 0
                
        elif field == 'graduation_mode':
            original_field = 'graduation'
            if original_field in user_profile:
                val = user_profile[original_field]
                if pd.notna(val) and val > 1900 and val < 2025 and val != 0:
                    processed_values[field] = float(val)
                else:
                    processed_values[field] = np.nan
            else:
                processed_values[field] = np.nan
                
        elif field.startswith('counters_'):
            metric_name = field.replace('counters_', '')
            if 'counters' in user_profile and user_profile['counters']:
                counters_metrics = extract_counters_metrics(user_profile['counters'])
                processed_values[field] = counters_metrics.get(metric_name, 0)
            else:
                processed_values[field] = 0
                
        elif original_field in user_profile:
            val = user_profile[original_field]
            
            if field in BINARY_FIELDS and field not in ['city_filled', 'is_closed_binary']:
                processed_values[field] = 1 if pd.notna(val) and val != 0 else 0
                
            elif field in NUMERIC_FIELDS:
                if pd.isna(val):
                    processed_values[field] = np.nan
                elif field in ['followers_count', 'count']:
                    if field == 'followers_count' and val > 1000000:
                        processed_values[field] = 1000000
                    elif field == 'count' and val > 10000:
                        processed_values[field] = 10000
                    else:
                        processed_values[field] = float(val)
                else:
                    processed_values[field] = float(val)
                    
            elif field in CATEGORICAL_FIELDS:
                processed_values[field] = str(val) if pd.notna(val) else 'Не указано'
                
            else:
                processed_values[field] = val
        else:
            if field in BINARY_FIELDS:
                processed_values[field] = 0
            elif field in NUMERIC_FIELDS:
                processed_values[field] = np.nan
            elif field in CATEGORICAL_FIELDS:
                processed_values[field] = 'Не указано'
            else:
                processed_values[field] = None
    
    # 4. СРАВНЕНИЕ СО СРЕДНИМ ПРОФИЛЕМ
    common_fields = []
    comparison_data = []
    
    for field in all_avg_fields:
        if field in processed_values:
            user_val = processed_values[field]
            
            if pd.isna(user_val) or user_val is None:
                continue
            if isinstance(user_val, (int, float)) and user_val == 0 and field in BINARY_FIELDS:
                continue
            if user_val == 'Не указано':
                continue
                
            common_fields.append(field)
            field_stats = avg_stats.get(field, {})
            
            if 'percent_filled' in field_stats:
                template_val = field_stats['percent_filled'] / 100
                user_bin = 1 if user_val > 0.5 else 0
                template_bin = 1 if template_val > 0.5 else 0
                match = user_bin == template_bin
                user_disp = f"{float(user_val)*100:.0f}%"
                template_disp = f"{template_val*100:.0f}%"
                
            elif 'median' in field_stats or 'mean' in field_stats or 'mode' in field_stats:
                if 'median' in field_stats:
                    template_val = field_stats['median']
                elif 'mean' in field_stats:
                    template_val = field_stats['mean']
                else:
                    template_val = field_stats.get('mode', 0)
                
                if template_val != 0:
                    threshold = 0.25 * abs(template_val)
                    match = abs(user_val - template_val) <= threshold
                else:
                    match = user_val == 0
                    
                user_disp = f"{user_val:.2f}"
                template_disp = f"{template_val:.2f}"
                
            elif 'most_common' in field_stats:
                template_val = field_stats['most_common'].get('value', 'Не указано')
                match = str(user_val) == str(template_val)
                user_disp = str(user_val)
                template_disp = str(template_val)
                
            else:
                continue
            
            match_text = "Совпадает со средним" if match else "Отличается от среднего"
            
            comparison_data.append({
                'Поле': translate_field_name(field),
                'Этот пользователь': user_disp,
                'Средний пользователь': template_disp,
                'Вывод': match_text
            })
    
    # 5. ВЫЧИСЛЕНИЕ МЕТРИКИ УДАЛЕННОСТИ
    user_numeric = []
    template_numeric = []
    binary_categorical_matches = 0
    binary_categorical_total = 0
    
    for field in common_fields:
        user_val = processed_values[field]
        field_stats = avg_stats.get(field, {})
        
        if 'percent_filled' in field_stats:
            binary_categorical_total += 1
            template_val = field_stats['percent_filled'] / 100
            user_bin = 1 if user_val > 0.5 else 0
            template_bin = 1 if template_val > 0.5 else 0
            if user_bin == template_bin:
                binary_categorical_matches += 1
            
            user_numeric.append(float(user_val))
            template_numeric.append(float(template_val))
            
        elif 'median' in field_stats or 'mean' in field_stats or 'mode' in field_stats:
            if 'median' in field_stats:
                template_val = field_stats['median']
            elif 'mean' in field_stats:
                template_val = field_stats['mean']
            else:
                template_val = field_stats.get('mode', 0)
            
            user_numeric.append(float(user_val))
            template_numeric.append(float(template_val))
            
        elif 'most_common' in field_stats:
            binary_categorical_total += 1
            template_val = field_stats['most_common'].get('value', 'Не указано')
            if str(user_val) == str(template_val):
                binary_categorical_matches += 1
    
    # Вычисляем метрики
    metrics = {}
    
    if binary_categorical_total > 0:
        categorical_similarity = (binary_categorical_matches / binary_categorical_total) * 100
        metrics['categorical_similarity'] = categorical_similarity
    
    if len(user_numeric) >= 2:
        user_array = np.array(user_numeric).reshape(1, -1)
        template_array = np.array(template_numeric).reshape(1, -1)
        
        try:
            cosine_sim = cosine_similarity(user_array, template_array)[0][0]
            metrics['cosine_similarity'] = cosine_sim
        except:
            pass
    
    # Общая метрика
    if 'categorical_similarity' in metrics and 'cosine_similarity' in metrics:
        overall_similarity = (metrics['categorical_similarity'] * 0.4 + 
                            metrics['cosine_similarity'] * 100 * 0.6)
    elif 'categorical_similarity' in metrics:
        overall_similarity = metrics['categorical_similarity']
    elif 'cosine_similarity' in metrics:
        overall_similarity = metrics['cosine_similarity'] * 100
    else:
        overall_similarity = 0
    
    # Интерпретация
    if overall_similarity >= 80:
        interpretation = f"очень похож на профиль {avg_profile_label}"
    elif overall_similarity >= 60:
        interpretation = f"похож на профиль {avg_profile_label}"
    elif overall_similarity >= 40:
        interpretation = f"умеренно отличается от профиля {avg_profile_label}"
    else:
        interpretation = f"сильно отличается от профиля {avg_profile_label}"
    
    # 6. ТОП-5 КЛЮЧЕВЫХ ОТЛИЧИЙ
    differences = []
    
    for field in common_fields:
        user_val = processed_values[field]
        field_stats = avg_stats.get(field, {})
        
        if 'percent_filled' in field_stats:
            template_val = field_stats['percent_filled'] / 100
            diff = abs(float(user_val) - float(template_val))
            differences.append((field, diff, user_val, template_val, 'binary'))
            
        elif 'median' in field_stats or 'mean' in field_stats or 'mode' in field_stats:
            if 'median' in field_stats:
                template_val = field_stats['median']
            elif 'mean' in field_stats:
                template_val = field_stats['mean']
            else:
                template_val = field_stats.get('mode', 0)
            
            if template_val != 0:
                diff = abs((user_val - template_val) / template_val)
            else:
                diff = abs(user_val)
            differences.append((field, diff, user_val, template_val, 'numeric'))
            
        elif 'most_common' in field_stats:
            template_val = field_stats['most_common'].get('value', 'Не указано')
            diff = 1.0 if str(user_val) != str(template_val) else 0.0
            differences.append((field, diff, user_val, template_val, 'categorical'))
    
    differences.sort(key=lambda x: x[1], reverse=True)
    
    top_differences = []
    for i, (field, diff, user_val, template_val, field_type) in enumerate(differences[:5], 1):
        field_name_ru = translate_field_name(field)
        
        if field_type == 'binary':
            user_str = f"{float(user_val)*100:.0f}%"
            template_str = f"{float(template_val)*100:.0f}%"
        elif field_type == 'numeric':
            user_str = f"{float(user_val):.2f}"
            template_str = f"{float(template_val):.2f}"
        else:
            user_str = str(user_val)
            template_str = str(template_val)
        
        top_differences.append({
            'index': i,
            'field': field_name_ru,
            'user': user_str,
            'template': template_str
        })
    
    # Все заполненные поля
    filled_info = []
    exclude_from_display = ['_id_friends', '_id_names', 'status_friends', 
                           'status_names', 'nickname', 'screen_name']
    
    for field, value in user_profile.items():
        if field in exclude_from_display:
            continue
        if pd.notna(value) and value not in ['', 0, '0', None]:
            field_ru = translate_field_name(field)
            value_ru = translate_value(field, value)
            if len(str(value_ru)) > 100:
                value_ru = str(value_ru)[:100] + "..."
            filled_info.append(f"• *{field_ru}*: {value_ru}")
    
    return {
        'user_profile': user_profile,
        'sex_text': sex_text,
        'comparison_data': comparison_data,
        'overall_similarity': overall_similarity,
        'interpretation': interpretation,
        'avg_profile_label': avg_profile_label,
        'top_differences': top_differences,
        'filled_info': filled_info,
        'metrics': metrics
    }, None

# ========== СОЗДАНИЕ ПОСТОЯННОЙ КЛАВИАТУРЫ ==========
def get_main_keyboard():
    """Создает постоянную клавиатуру"""
    keyboard = ReplyKeyboardMarkup(
        keyboard=[
            [KeyboardButton(text="📊 Анализ профиля")],
            [KeyboardButton(text="📈 Средние профили"), KeyboardButton(text="❓ Помощь")]
        ],
        resize_keyboard=True
    )
    return keyboard

# ========== ХРАНИЛИЩЕ ДЛЯ ПОСЛЕДНЕГО ID ==========
user_last_id = {}

# ========== КОМАНДЫ БОТА ==========
@dp.message(Command("start"))
async def cmd_start(message: types.Message):
    """Обработчик команды /start"""
    welcome_text = """
🤖 *Добро пожаловать в бот анализа профилей!*

Используйте кнопки ниже или команды:

📊 *Анализ профиля* - проанализировать профиль по ID
📈 *Средние профили* - статистика по мужчинам и женщинам
❓ *Помощь* - информация о боте

"""
    await message.answer(welcome_text, parse_mode="Markdown", reply_markup=get_main_keyboard())

@dp.message(Command("help"))
async def cmd_help(message: types.Message):
    """Команда /help"""
    help_text = """
📖 *Помощь по командам:*

/start - Запустить бота и показать меню
/analyze <id> - Анализ профиля по ID
/avg - Показать средние профили (статистику)
/help - Эта справка

*Пример использования:*
`/analyze b4b1df68-3289-4888-b96e-8b16c3fbdd2b`

*Кнопки:*
• 📊 Анализ профиля - показать примеры ID
• 📈 Средние профили - статистика по мужчинам/женщинам
• ❓ Помощь - подробная информация
"""
    await message.answer(help_text, parse_mode="Markdown")
        
@dp.message(Command("avg"))
async def cmd_avg(message: types.Message):
    """Команда /avg - средние профили"""
    male_count = avg_profiles["metadata"]["male_count"]
    female_count = avg_profiles["metadata"]["female_count"]
    
    stats_text = f"""
📊 *СРЕДНИЕ ПРОФИЛИ*

*Общая статистика:*
├ Мужчин: {male_count}
├ Женщин: {female_count}
└ Всего: {male_count + female_count}

*Средний мужчина (ключевые поля):*
"""
    
    male_key_fields = ['age', 'followers_count', 'count', 'city_filled', 'social_activity_score']
    for field in male_key_fields:
        if field in avg_profiles["male"]:
            stats = avg_profiles["male"][field]
            field_name = translate_field_name(field)
            
            if 'median' in stats:
                stats_text += f"├ {field_name}: {stats['median']:.1f}\n"
            elif 'mean' in stats:
                stats_text += f"├ {field_name}: {stats['mean']:.1f}\n"
            elif 'percent_filled' in stats:
                stats_text += f"├ {field_name}: {stats['percent_filled']:.1f}%\n"
            elif 'most_common' in stats:
                stats_text += f"├ {field_name}: {stats['most_common']['value']}\n"
    
    stats_text += "\n*Средняя женщина (ключевые поля):*\n"
    
    for field in male_key_fields:
        if field in avg_profiles["female"]:
            stats = avg_profiles["female"][field]
            field_name = translate_field_name(field)
            
            if 'median' in stats:
                stats_text += f"├ {field_name}: {stats['median']:.1f}\n"
            elif 'mean' in stats:
                stats_text += f"├ {field_name}: {stats['mean']:.1f}\n"
            elif 'percent_filled' in stats:
                stats_text += f"├ {field_name}: {stats['percent_filled']:.1f}%\n"
            elif 'most_common' in stats:
                stats_text += f"├ {field_name}: {stats['most_common']['value']}\n"
    
    keyboard = InlineKeyboardBuilder()
    keyboard.add(InlineKeyboardButton(text="📈 Мужчины детально", callback_data="avg_male"))
    keyboard.add(InlineKeyboardButton(text="📊 Женщины детально", callback_data="avg_female"))
    
    await message.answer(stats_text, parse_mode="Markdown", reply_markup=keyboard.as_markup())

@dp.message(Command("analyze"))
async def cmd_analyze(message: types.Message):
    """Команда /analyze <id>"""
    args = message.text.split()
    if len(args) < 2:
        await message.answer("❌ Укажите ID профиля\nПример: /analyze b4b1df68-3289-4888-b96e-8b16c3fbdd2b")
        return
    
    user_id = args[1]
    user_last_id[message.from_user.id] = user_id
    
    wait_msg = await message.answer("⏳ Анализирую профиль...")
    
    # Поиск профиля
    user_profile = None
    for idx, row in df_processed.iterrows():
        if str(row.get('id', '')) == str(user_id):
            user_profile = row.to_dict()
            break
    
    if user_profile is None:
        await wait_msg.delete()
        await message.answer("❌ Профиль не найден в базе данных")
        return
    
    # Краткая информация
    first_name = user_profile.get('first_name', 'Не указано')
    last_name = user_profile.get('last_name', '')
    full_name = f"{first_name} {last_name}".strip()
    
    user_sex = user_profile.get('sex')
    if user_sex == 1:
        sex_text = "👩 Женский"
    elif user_sex == 2:
        sex_text = "👨 Мужской"
    else:
        sex_text = "❓ Пол не указан"
    
    brief_info = f"""
📋 *ИНФОРМАЦИЯ О ПРОФИЛЕ*

├ Пользователь: {full_name}
└ Пол: {sex_text}
"""
    
    await wait_msg.delete()
    await message.answer(brief_info, parse_mode="Markdown")
    
    # Кнопки выбора
    keyboard = InlineKeyboardBuilder()
    keyboard.row(InlineKeyboardButton(text="📋 Все заполненные поля", callback_data=f"fields_{user_id}"))
    keyboard.row(InlineKeyboardButton(text="📊 Сравнение со средним профилем", callback_data=f"compare_{user_id}"))
    
    await message.answer(
        "🔍 *Выберите действие:*",
        parse_mode="Markdown",
        reply_markup=keyboard.as_markup()
    )

# ========== ОБРАБОТЧИКИ ДЛЯ ТЕКСТОВЫХ СООБЩЕНИЙ (КНОПОК) ==========

@dp.message(lambda message: message.text == "📈 Средние профили")
async def btn_avg(message: types.Message):
    """Обработчик кнопки 'Средние профили'"""
    # Просто вызываем ту же функцию, что и для команды /avg
    await cmd_avg(message)

@dp.message(lambda message: message.text == "❓ Помощь")
async def btn_help(message: types.Message):
    """Обработчик кнопки 'Помощь'"""
    help_text = """
📖 *Помощь по боту:*

*Команды:*
/start - Главное меню
/analyze <id> - Анализ профиля по ID
/avg - Показать средние профили

*Кнопки:*
📊 Анализ профиля - примеры ID для анализа
📈 Средние профили - статистика по мужчинам и женщинам
❓ Помощь - эта информация

*Пример использования:*
`/analyze b4b1df68-3289-4888-b96e-8b16c3fbdd2b`
"""
    await message.answer(help_text, parse_mode="Markdown")

@dp.message(lambda message: message.text == "📊 Анализ профиля")
async def btn_analyze(message: types.Message):
    """Обработчик кнопки 'Анализ профиля'"""
    # Показываем примеры ID из базы данных
    try:
        sample_ids = df_processed['id'].dropna().sample(3, random_state=42).tolist()
        examples_text = "📋 *Примеры ID для тестирования:*\n\n"
        for i, sample_id in enumerate(sample_ids, 1):
            examples_text += f"{i}. `{sample_id}`\n"
        
        examples_text += "\nВведите команду: `/analyze <ID>`\n\n"
        examples_text += "*Пример:* `/analyze {}`".format(sample_ids[0] if sample_ids else "ваш_ID")
        
        await message.answer(examples_text, parse_mode="Markdown")
    except Exception as e:
        await message.answer(f"Произошла ошибка: {e}\n\nПросто введите: `/analyze ваш_ID`", parse_mode="Markdown")

       
@dp.callback_query(lambda c: c.data.startswith("fields_"))
async def show_all_fields(callback: types.CallbackQuery):
    """Показать все заполненные поля"""
    user_id = callback.data.split("_", 1)[1]
    
    user_profile = None
    for idx, row in df_processed.iterrows():
        if str(row.get('id', '')) == str(user_id):
            user_profile = row.to_dict()
            break
    
    if not user_profile:
        await callback.answer("Профиль не найден")
        return
    
    fields_text = "📋 *ВСЕ ЗАПОЛНЕННЫЕ ПОЛЯ:*\n\n"
    
    exclude_from_display = ['_id_friends', '_id_names', 'status_friends', 
                           'status_names', 'nickname', 'screen_name']
    
    for field, value in user_profile.items():
        if field in exclude_from_display:
            continue
        if pd.notna(value) and value not in ['', 0, '0', None]:
            field_ru = translate_field_name(field)
            value_ru = translate_value(field, value)
            
            if len(str(value_ru)) > 50:
                value_ru = str(value_ru)[:50] + "..."
            
            fields_text += f"• *{field_ru}*: {value_ru}\n"
    
    # Разбиваем на части если слишком длинно
    if len(fields_text) > 4000:
        parts = [fields_text[i:i+4000] for i in range(0, len(fields_text), 4000)]
        for part in parts:
            await callback.message.answer(part, parse_mode="Markdown")
    else:
        await callback.message.answer(fields_text, parse_mode="Markdown")
    
    await callback.answer()

@dp.callback_query(lambda c: c.data.startswith("compare_"))
async def show_comparison(callback: types.CallbackQuery):
    """Показать сравнение со средним профилем"""
    user_id = callback.data.split("_", 1)[1]
    
    await callback.message.answer("⏳ Выполняю детальное сравнение...")
    
    result, error = await analyze_profile_full(user_id, df_processed)
    
    if error:
        await callback.message.answer(error)
        await callback.answer()
        return
    
    # 1. Таблица сравнения
    if result['comparison_data']:
        df_compare = pd.DataFrame(result['comparison_data'])
        table_image = create_comparison_table_image(df_compare)
        
        await callback.message.answer_photo(
            types.BufferedInputFile(table_image.read(), filename="comparison.png"),
            caption=f"*📋 Сравнение с профилем {result['avg_profile_label']}*",
            parse_mode="Markdown"
        )
    
    # 2. Диаграмма метрики удаленности
    chart_image = create_similarity_chart(
        result['overall_similarity'],
        result['avg_profile_label']
    )
    
    await callback.message.answer_photo(
        types.BufferedInputFile(chart_image.read(), filename="similarity.png"),
        caption=f"📊 *ОБЩАЯ МЕТРИКА УДАЛЕННОСТИ: {result['overall_similarity']:.1f}%*\n\nИНТЕРПРЕТАЦИЯ: Профиль {result['interpretation']}",
        parse_mode="Markdown"
    )
    
    # 3. ТОП-5 ключевых отличий
    if result['top_differences']:
        diff_text = "🔝 *ТОП-5 КЛЮЧЕВЫХ ОТЛИЧИЙ:*\n\n*Наибольшие отличия (по убыванию):*\n\n"
        
        for diff in result['top_differences']:
            diff_text += f"{diff['index']}. *{diff['field']}*:\n"
            diff_text += f"   👤 Пользователь: {diff['user']}\n"
            diff_text += f"   📊 Среднее: {diff['template']}\n\n"
        
        await callback.message.answer(diff_text, parse_mode="Markdown")
    
    await callback.answer()

@dp.callback_query(lambda c: c.data == "avg_male")
async def show_male_details(callback: types.CallbackQuery):
    """Детали по мужчинам"""
    details = "📈 *Средний мужчина (детально):*\n\n"
    
    for field, stats in list(avg_profiles["male"].items())[:15]:
        field_name = translate_field_name(field)
        
        if 'percent_filled' in stats:
            details += f"• {field_name}: {stats['percent_filled']:.1f}%\n"
        elif 'median' in stats:
            details += f"• {field_name}: {stats['median']:.1f}\n"
        elif 'mean' in stats:
            details += f"• {field_name}: {stats['mean']:.1f}\n"
        elif 'most_common' in stats:
            details += f"• {field_name}: {stats['most_common']['value']}\n"
    
    await callback.message.answer(details, parse_mode="Markdown")
    await callback.answer()

@dp.callback_query(lambda c: c.data == "avg_female")
async def show_female_details(callback: types.CallbackQuery):
    """Детали по женщинам"""
    details = "📊 *Средняя женщина (детально):*\n\n"
    
    for field, stats in list(avg_profiles["female"].items())[:15]:
        field_name = translate_field_name(field)
        
        if 'percent_filled' in stats:
            details += f"• {field_name}: {stats['percent_filled']:.1f}%\n"
        elif 'median' in stats:
            details += f"• {field_name}: {stats['median']:.1f}\n"
        elif 'mean' in stats:
            details += f"• {field_name}: {stats['mean']:.1f}\n"
        elif 'most_common' in stats:
            details += f"• {field_name}: {stats['most_common']['value']}\n"
    
    await callback.message.answer(details, parse_mode="Markdown")
    await callback.answer()

# ========== ОБРАБОТКА ОСТАЛЬНЫХ СООБЩЕНИЙ ==========

@dp.message()
async def handle_other_messages(message: types.Message):
    """Обработка всех других сообщений (не команд и не кнопок)"""
    if message.text and not message.text.startswith('/'):
        # Если это не команда и не кнопка, показываем меню
        await message.answer(
            "Используйте кнопки меню или команды:\n\n"
            "/start - Главное меню\n"
            "/help - Помощь\n"
            "/analyze <ID> - Анализ профиля",
            reply_markup=get_main_keyboard()
        )
    
# ========== ЗАПУСК БОТА ==========
async def main():
    print("🤖 Бот запущен...")
    print(f"📊 Загружено профилей: {len(df_processed)}")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main()).message(Command("start"))
async def cmd_start(message: types.Message):
    """Команда /start"""
    welcome_text = """
🤖 *Добро пожаловать в бот анализа профилей!*

Используйте кнопки ниже или команды:

/help - информация о боте
/analyze <ID> - проанализировать профиль по ID
/avg - статистика по мужчинам и женщинам

Для анализа введите: `/analyze <ID>`
Пример: `/analyze b4b1df68-3289-4888-b96e-8b16c3fbdd2b`
"""
    await message.answer(welcome_text, parse_mode="Markdown", reply_markup=get_main_keyboard())

@dp.message(Command("help"))
async def cmd_help(message: types.Message):
    """Команда /help"""
    help_text = """
📖 *Помощь по командам:*

/analyze <id> - Анализ профиля по ID
• Краткая информация о пользователе
• Все заполненные поля
• Сравнение со средним профилем
• Метрика удаленности
• ТОП-5 ключевых отличий

/avg - Средние профили
• Статистика по мужчинам и женщинам

Пример: `/analyze b4b1df68-3289-4888-b96e-8b16c3fbdd2b`
"""
    await message.answer(help_text, parse_mode="Markdown")

@dp.message(lambda message: message.text == "❓ Помощь")
async def btn_help(message: types.Message):
    """Кнопка помощи"""
    await cmd_help(message)

@dp.message(lambda message: message.text == "📈 Средние профили")
async def btn_avg(message: types.Message):
    """Кнопка средних профилей"""
    await cmd_avg(message)

@dp.message(lambda message: message.text == "📊 Анализ профиля")
async def btn_analyze(message: types.Message):
    """Кнопка анализа"""
    # Показываем примеры ID
    sample_ids = df_processed['id'].dropna().sample(3, random_state=42).tolist()
    examples_text = "📋 *Примеры ID для тестирования:*\n\n"
    for i, sample_id in enumerate(sample_ids, 1):
        examples_text += f"{i}. `{sample_id}`\n"
    
    examples_text += "\nВведите команду: `/analyze <ID>`"
    await message.answer(examples_text, parse_mode="Markdown")

@dp.message(Command("avg"))
async def cmd_avg(message: types.Message):
    """Команда /avg - средние профили"""
    male_count = avg_profiles["metadata"]["male_count"]
    female_count = avg_profiles["metadata"]["female_count"]
    
    stats_text = f"""
📊 *СРЕДНИЕ ПРОФИЛИ*

*Общая статистика:*
├ Мужчин: {male_count}
├ Женщин: {female_count}
└ Всего: {male_count + female_count}

*Средний мужчина (ключевые поля):*
"""
    
    male_key_fields = ['age', 'followers_count', 'count', 'city_filled', 'social_activity_score']
    for field in male_key_fields:
        if field in avg_profiles["male"]:
            stats = avg_profiles["male"][field]
            field_name = translate_field_name(field)
            
            if 'median' in stats:
                stats_text += f"├ {field_name}: {stats['median']:.1f}\n"
            elif 'mean' in stats:
                stats_text += f"├ {field_name}: {stats['mean']:.1f}\n"
            elif 'percent_filled' in stats:
                stats_text += f"├ {field_name}: {stats['percent_filled']:.1f}%\n"
            elif 'most_common' in stats:
                stats_text += f"├ {field_name}: {stats['most_common']['value']}\n"
    
    stats_text += "\n*Средняя женщина (ключевые поля):*\n"
    
    for field in male_key_fields:
        if field in avg_profiles["female"]:
            stats = avg_profiles["female"][field]
            field_name = translate_field_name(field)
            
            if 'median' in stats:
                stats_text += f"├ {field_name}: {stats['median']:.1f}\n"
            elif 'mean' in stats:
                stats_text += f"├ {field_name}: {stats['mean']:.1f}\n"
            elif 'percent_filled' in stats:
                stats_text += f"├ {field_name}: {stats['percent_filled']:.1f}%\n"
            elif 'most_common' in stats:
                stats_text += f"├ {field_name}: {stats['most_common']['value']}\n"
    
    keyboard = InlineKeyboardBuilder()
    keyboard.add(InlineKeyboardButton(text="📈 Мужчины детально", callback_data="avg_male"))
    keyboard.add(InlineKeyboardButton(text="📊 Женщины детально", callback_data="avg_female"))
    
    await message.answer(stats_text, parse_mode="Markdown", reply_markup=keyboard.as_markup())

@dp.message(Command("analyze"))
async def cmd_analyze(message: types.Message):
    """Команда /analyze <id>"""
    args = message.text.split()
    if len(args) < 2:
        await message.answer("❌ Укажите ID профиля\nПример: /analyze b4b1df68-3289-4888-b96e-8b16c3fbdd2b")
        return
    
    user_id = args[1]
    
    wait_msg = await message.answer("⏳ Анализирую профиль...")
    
    # Поиск профиля
    user_profile = None
    for idx, row in df_processed.iterrows():
        if str(row.get('id', '')) == str(user_id):
            user_profile = row.to_dict()
            break
    
    if user_profile is None:
        await wait_msg.delete()
        await message.answer("❌ Профиль не найден в базе данных")
        return
    
    # Краткая информация
    first_name = user_profile.get('first_name', 'Не указано')
    last_name = user_profile.get('last_name', '')
    full_name = f"{first_name} {last_name}".strip()
    
    user_sex = user_profile.get('sex')
    if user_sex == 1:
        sex_text = "👩 Женский"
    elif user_sex == 2:
        sex_text = "👨 Мужской"
    else:
        sex_text = "❓ Пол не указан"
    
    brief_info = f"""
📋 *ИНФОРМАЦИЯ О ПРОФИЛЕ*

├ Пользователь: {full_name}
└ Пол: {sex_text}
"""
    
    await wait_msg.delete()
    await message.answer(brief_info, parse_mode="Markdown")
    
    # Кнопки выбора
    keyboard = InlineKeyboardBuilder()
    keyboard.row(InlineKeyboardButton(text="📋 Все заполненные поля", callback_data=f"fields_{user_id}"))
    keyboard.row(InlineKeyboardButton(text="📊 Сравнение со средним профилем", callback_data=f"compare_{user_id}"))
    
    await message.answer(
        "🔍 *Выберите действие:*",
        parse_mode="Markdown",
        reply_markup=keyboard.as_markup()
    )

@dp.callback_query(lambda c: c.data.startswith("fields_"))
async def show_all_fields(callback: types.CallbackQuery):
    """Показать все заполненные поля"""
    user_id = callback.data.split("_", 1)[1]
    
    user_profile = None
    for idx, row in df_processed.iterrows():
        if str(row.get('id', '')) == str(user_id):
            user_profile = row.to_dict()
            break
    
    if not user_profile:
        await callback.answer("Профиль не найден")
        return
    
    fields_text = "📋 *ВСЕ ЗАПОЛНЕННЫЕ ПОЛЯ:*\n\n"
    
    exclude_from_display = ['_id_friends', '_id_names', 'status_friends', 
                           'status_names', 'nickname', 'screen_name']
    
    for field, value in user_profile.items():
        if field in exclude_from_display:
            continue
        if pd.notna(value) and value not in ['', 0, '0', None]:
            field_ru = translate_field_name(field)
            value_ru = translate_value(field, value)
            
            if len(str(value_ru)) > 50:
                value_ru = str(value_ru)[:50] + "..."
            
            fields_text += f"• *{field_ru}*: {value_ru}\n"
    
    # Разбиваем на части если слишком длинно
    if len(fields_text) > 4000:
        parts = [fields_text[i:i+4000] for i in range(0, len(fields_text), 4000)]
        for part in parts:
            await callback.message.answer(part, parse_mode="Markdown")
    else:
        await callback.message.answer(fields_text, parse_mode="Markdown")
    
    await callback.answer()

@dp.callback_query(lambda c: c.data.startswith("compare_"))
async def show_comparison(callback: types.CallbackQuery):
    """Показать сравнение со средним профилем"""
    user_id = callback.data.split("_", 1)[1]
    
    await callback.message.answer("⏳ Выполняю детальное сравнение...")
    
    result, error = await analyze_profile_full(user_id, df_processed)
    
    if error:
        await callback.message.answer(error)
        await callback.answer()
        return
    
    # 1. Таблица сравнения
    if result['comparison_data']:
        df_compare = pd.DataFrame(result['comparison_data'])
        table_image = create_comparison_table_image(df_compare)
        
        await callback.message.answer_photo(
            types.BufferedInputFile(table_image.read(), filename="comparison.png"),
            caption=f"📋 *Сравнение с {result['avg_profile_label']}*",
            parse_mode="Markdown"
        )
    
    # 2. Диаграмма метрики удаленности
    chart_image = create_similarity_chart(
        result['overall_similarity'],
        result['avg_profile_label']
    )
    
    await callback.message.answer_photo(
        types.BufferedInputFile(chart_image.read(), filename="similarity.png"),
        caption=f"📊 *ОБЩАЯ МЕТРИКА УДАЛЕННОСТИ: {result['overall_similarity']:.1f}%*\n\nИНТЕРПРЕТАЦИЯ: профиль {result['interpretation']}",
        parse_mode="Markdown"
    )
    
    # 3. ТОП-5 ключевых отличий
    if result['top_differences']:
        diff_text = "🔝 *ТОП-5 КЛЮЧЕВЫХ ОТЛИЧИЙ:*\n\n*Наибольшие отличия (по убыванию):*\n\n"
        
        for diff in result['top_differences']:
            diff_text += f"{diff['index']}. *{diff['field']}*:\n"
            diff_text += f"   👤 Пользователь: {diff['user']}\n"
            diff_text += f"   📊 Среднее: {diff['template']}\n\n"
        
        await callback.message.answer(diff_text, parse_mode="Markdown")
    
    await callback.answer()

@dp.callback_query(lambda c: c.data == "avg_male")
async def show_male_details(callback: types.CallbackQuery):
    """Детали по мужчинам"""
    details = "📈 *Средний мужчина (детально):*\n\n"
    
    for field, stats in list(avg_profiles["male"].items())[:15]:
        field_name = translate_field_name(field)
        
        if 'percent_filled' in stats:
            details += f"• {field_name}: {stats['percent_filled']:.1f}%\n"
        elif 'median' in stats:
            details += f"• {field_name}: {stats['median']:.1f}\n"
        elif 'mean' in stats:
            details += f"• {field_name}: {stats['mean']:.1f}\n"
        elif 'most_common' in stats:
            details += f"• {field_name}: {stats['most_common']['value']}\n"
    
    await callback.message.answer(details, parse_mode="Markdown")
    await callback.answer()

@dp.callback_query(lambda c: c.data == "avg_female")
async def show_female_details(callback: types.CallbackQuery):
    """Детали по женщинам"""
    details = "📊 *Средняя женщина (детально):*\n\n"
    
    for field, stats in list(avg_profiles["female"].items())[:15]:
        field_name = translate_field_name(field)
        
        if 'percent_filled' in stats:
            details += f"• {field_name}: {stats['percent_filled']:.1f}%\n"
        elif 'median' in stats:
            details += f"• {field_name}: {stats['median']:.1f}\n"
        elif 'mean' in stats:
            details += f"• {field_name}: {stats['mean']:.1f}\n"
        elif 'most_common' in stats:
            details += f"• {field_name}: {stats['most_common']['value']}\n"
    
    await callback.message.answer(details, parse_mode="Markdown")
    await callback.answer()

# ========== ЗАПУСК БОТА ==========
async def main():
    print("🤖 Бот запущен...")
    print(f"📊 Загружено профилей: {len(df_processed)}")
    await dp.start_polling(bot)

if __name__ == "__main__":
    asyncio.run(main())