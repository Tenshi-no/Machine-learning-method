from pathlib import Path

def save_plot(fig, filename="graph"):
    current_dir = Path(__file__).resolve().parent
    
    fig.write_html(current_dir / f"{filename}.html")
    
    try:
        fig.write_image(current_dir / f"{filename}.png", scale=2)
    except Exception:
        pass  # Если kaleido не установлен, просто пропускаем PNG без ошибки
        
    print(f"График '{filename}' сохранен в папку: {current_dir}")
