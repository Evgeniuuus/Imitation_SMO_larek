import random
import heapq


lambdochka = 10 / 60
mu = 1 / 5
M = 4

rho = lambdochka / mu

if abs(rho - 1.0) < 1e-9:
    P0 = 1 / (M + 1)
else:
    P0 = (1 - rho) / (1 - rho ** (M + 1))

Pn_analytical = P0 * rho ** M

print(f"Аналитическая вероятность отказа: {Pn_analytical:.6f}")

event_queue = []
t = random.expovariate(lambdochka)
heapq.heappush(event_queue, (t, 'arrival', None))

n = 0
arrivals = 0
rejected = 0

T_end = 1e6

while event_queue:
    t, event_type, _ = heapq.heappop(event_queue)
    if t > T_end:
        break

    if event_type == 'arrival':
        arrivals += 1
        if n < M:
            n += 1
            if n == 1:
                service_time = random.expovariate(mu)
                heapq.heappush(event_queue, (t + service_time, 'departure', None))
        else:
            rejected += 1

        inter_arrival = random.expovariate(lambdochka)
        heapq.heappush(event_queue, (t + inter_arrival, 'arrival', None))

    elif event_type == 'departure':
        n -= 1
        if n > 0:
            service_time = random.expovariate(mu)
            heapq.heappush(event_queue, (t + service_time, 'departure', None))

Pn_imitation = rejected / arrivals if arrivals > 0 else 0.0

abs_error = abs(Pn_imitation - Pn_analytical)

print(f"Имитационная вероятность отказа: {Pn_imitation:.6f}")
print(f"Абсолютная ошибка: {abs_error:.6f}")
print(f"\nВсего заявок: {arrivals}, отказов: {rejected}")
