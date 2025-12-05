import numpy as np
import pandas as pd
import heapq
import random


lambdochka = 10 / 60
mu = 1 / 5
M = 4
sim_time = 1000000
reps = 100

rho = lambdochka / mu

if abs(rho - 1.0) < 1e-9:
    P0 = 1 / (M + 1)
else:
    P0 = (1 - rho) / (1 - rho ** (M + 1))

Pn_analytical = P0 * rho ** M
print(f"Аналитическая вероятность отказа: {Pn_analytical:.6f}")


def make_imitation(lam, mu, M, T_max):

    events = []
    first_arrival = np.random.exponential(1 / lam)
    heapq.heappush(events, (first_arrival, "arrival"))

    t = 0.0
    server_busy_until = 0.0
    queue_length = 0
    current_in_system = 0

    served = 0
    denied = 0
    total_arrivals = 0

    while events:
        event_time, etype = heapq.heappop(events)
        if event_time > T_max:
            break

        t = event_time

        if etype == "arrival":
            total_arrivals += 1

            next_arr = t + np.random.exponential(1 / lam)
            heapq.heappush(events, (next_arr, "arrival"))

            if current_in_system < M:
                current_in_system += 1

                if t >= server_busy_until:
                    service_end = t + np.random.exponential(1 / mu)
                    server_busy_until = service_end
                    heapq.heappush(events, (service_end, "departure"))
                else:
                    queue_length += 1
            else:
                denied += 1

        elif etype == "departure":
            served += 1
            current_in_system -= 1

            if queue_length > 0:
                queue_length -= 1
                service_end = t + np.random.exponential(1 / mu)
                server_busy_until = service_end
                heapq.heappush(events, (service_end, "departure"))

    total = served + denied
    p_block = denied / total_arrivals if total_arrivals > 0 else 0.0
    p_accept = served / total_arrivals if total_arrivals > 0 else 0.0

    return served, denied, total_arrivals, p_block, p_accept


print("Однократная имитация:")
served, denied, total_arrivals, p_block, p_accept = make_imitation(lambdochka, mu, M, sim_time)
print(f"Всего заявок: {total_arrivals}")
print(f"Обслужено: {served}")
print(f"Отклонено: {denied}")
print(f"Имитационная вероятность отказа: {p_block:.6f}")
print(f"Абсолютная ошибка: {abs(p_block - Pn_analytical):.6f}")

print(f"\nМножественные имитации ({reps} повторений):")
results = []
for i in range(reps):
    served, denied, total_arrivals, p_block, p_accept = make_imitation(lambdochka, mu, M, sim_time)
    results.append([served, denied, total_arrivals, p_block, p_accept])


df = pd.DataFrame(
    results,
    columns=["Обслужено", "Отклонено", "Всего заявок", "Вероятность отказа", "Вероятность обслуживания"],
    index=[f"{i + 1}" for i in range(reps)]
)

print(f"\nРезультаты {reps} имитаций:")
print(df.head(10))

print(f"\nСтатистика по {reps} имитациям:")
print(f"Средняя вероятность отказа: {df['Вероятность отказа'].mean():.6f}")
print(f"Аналитическая вероятность отказа: {Pn_analytical:.6f}")
print(f"Средняя абсолютная ошибка: {abs(df['Вероятность отказа'].mean() - Pn_analytical):.6f}")
print(f"Стандартное отклонение вероятности отказа: {df['Вероятность отказа'].std():.6f}")
print(f"Доверительный интервал (95%): "
      f"[{df['Вероятность отказа'].mean() - 1.96 * df['Вероятность отказа'].std() / np.sqrt(reps):.6f}, "
      f"{df['Вероятность отказа'].mean() + 1.96 * df['Вероятность отказа'].std() / np.sqrt(reps):.6f}]")

