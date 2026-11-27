from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import norm

STEPS = ['step1_opened', 'step2_entered', 'step3_confirmed', 'step4_success']
LABELS = ['Открыли форму', 'Ввели реквизиты', 'Подтвердили', 'Успешная оплата']
COLORS = {'A': '#64748b', 'B': '#2563eb'}


def clean_data(file_path):
    users = pd.read_excel(file_path, sheet_name='Пользователи')
    payments = pd.read_excel(file_path, sheet_name='Платежи')
    print(f'Исходные данные: пользователей {len(users)}, платежей {len(payments)}')
    assert not users.user_id.duplicated().any(), 'Неоднозначные дубли user_id'
    assert not payments.payment_id.duplicated().any(), 'Дубли payment_id: требуется расследование'
    users['group'] = users['group'].astype('string').str.strip()
    payments['group'] = payments['group'].astype('string').str.strip()
    users.loc[~users.age.between(0, 110), 'age'] = np.nan
    users['city'] = users['city'].fillna('Неизвестно')
    users['device_type'] = users['device_type'].fillna('Неизвестно')
    bad_users = users.group.isna() | ~users.group.isin(['A', 'B'])
    print('Пользователи без корректной группы:', bad_users.sum())
    users_clean = users.loc[~bad_users].copy()

    p = payments.merge(users_clean[['user_id', 'group', 'city', 'device_type']],
                       on='user_id', how='left', suffixes=('_payment', '_user'), validate='many_to_one')
    bad_user = p.group_user.isna()
    bad_group = p.group_payment.ne(p.group_user).fillna(False)
    bad_period = p.step1_opened.isna() | ~p.step1_opened.between(
        pd.Timestamp('2024-04-01'), pd.Timestamp('2024-04-30 23:59:59'))
    bad_sequence = pd.Series(False, index=p.index)
    for prev, nxt in zip(STEPS, STEPS[1:]):
        bad_sequence |= p[nxt].notna() & (p[prev].isna() | (p[nxt] < p[prev]))
    excluded = bad_user | bad_group | bad_period | bad_sequence
    print('Платежи: неизвестный пользователь:', bad_user.sum(),
          '| конфликт группы:', bad_group.sum(),
          '| вне периода:', bad_period.sum(), '| неверная воронка:', bad_sequence.sum())
    print('Уникальных исключенных платежей:', excluded.sum())
    p.loc[excluded, ['payment_id', 'user_id', 'group_payment', 'group_user']].to_csv(
        OUTPUT / 'excluded_payments.csv', index=False)
    p = p.loc[~excluded].copy().rename(columns={'group_user': 'group'})
    p = p.drop(columns='group_payment')
    for i, step in enumerate(STEPS, start=1):
        p[f's{i}'] = p[step].notna().astype(int)
    return users_clean, p


def metrics(p):
    result = []
    for g in ('A', 'B'):
        d = p[p.group == g]
        n = len(d)
        row = {'group': g, 'attempts': n, 'users_active': d.user_id.nunique()}
        for i in range(1, 5):
            row[f'n{i}'] = int(d[f's{i}'].sum())
            row[f'cr1_{i}'] = row[f'n{i}'] / row['n1']
        for i in range(1, 4):
            row[f'cr{i}_{i+1}'] = row[f'n{i+1}'] / row[f'n{i}']
        active = d.groupby('user_id').s4.max()
        row['user_cr'] = active.mean()
        row['user_successes'] = int(active.sum())
        row['mean_attempts_per_user'] = n / len(active)
        row['median_fill_min'] = ((d.step2_entered - d.step1_opened)
                                  .dt.total_seconds() / 60).median()
        result.append(row)
    return pd.DataFrame(result).set_index('group')


def cluster_bootstrap(p, repeats=12000, seed=42):
    #сэмплируем пользователей, сохраняя внутри них все платежи
    rng = np.random.default_rng(seed)
    group_arrays = {}
    for g in ['A', 'B']:
        agg = p.loc[p.group == g].groupby('user_id').agg(attempts=('s1', 'sum'), success=('s4', 'sum'))
        group_arrays[g] = agg[['attempts', 'success']].to_numpy(dtype=float)
    estimates = np.empty(repeats)
    for start in range(0, repeats, 1000):
        k = min(1000, repeats - start)
        rates = {}
        for g, x in group_arrays.items():
            idx = rng.integers(0, len(x), size=(k, len(x)))
            totals = x[idx].sum(axis=1)
            rates[g] = totals[:, 1] / totals[:, 0]
        estimates[start:start+k] = rates['B'] - rates['A']
    return tuple(np.quantile(estimates, [.025, .975]))


def user_ztest(p):
    """вторичный тест: бинарный успех хотя бы один раз на активного пользователя"""
    df = p.groupby(['group', 'user_id']).s4.max().reset_index()
    s = df.groupby('group').s4.agg(['sum', 'count'])
    a, b = s.loc['A'], s.loc['B']
    pa, pb = a['sum']/a['count'], b['sum']/b['count']
    pooled = (a['sum'] + b['sum']) / (a['count'] + b['count'])
    se = np.sqrt(pooled * (1 - pooled) * (1/a['count'] + 1/b['count']))
    z = (pb - pa)/se
    return z, 2*norm.sf(abs(z))


def permutation_test(p, repeats=20000, seed=123):
    """дополнительный тест: перестановка A/B меток между кластерами-пользователями.
    учитывает неравенство числа попыток; предполагает обменность пользователей под H0
    """
    agg = p.groupby(['group', 'user_id']).agg(n=('s1','sum'), y=('s4','sum')).reset_index()
    x = agg[['n', 'y']].to_numpy()
    na = (agg.group == 'A').sum()
    observed = (agg.loc[agg.group == 'B','y'].sum()/agg.loc[agg.group == 'B','n'].sum()
                - agg.loc[agg.group == 'A','y'].sum()/agg.loc[agg.group == 'A','n'].sum())
    rng = np.random.default_rng(seed)
    more_extreme = 0
    for _ in range(repeats):
        order = rng.permutation(len(x))
        a = x[order[:na]].sum(axis=0)
        b = x[order[na:]].sum(axis=0)
        diff = b[1]/b[0] - a[1]/a[0]
        more_extreme += abs(diff) >= abs(observed)
    return (more_extreme + 1)/(repeats + 1)


def draw_plots(m, p, ci):
    plt.rcParams.update({'font.size': 11, 'font.family': 'DejaVu Sans', 'axes.spines.top': False,
                         'axes.spines.right': False})
    # cквозная конверсия по этапам
    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(4)
    for g in ['A', 'B']:
        y = [m.loc[g, f'cr1_{i}'] * 100 for i in range(1, 5)]
        ax.plot(x, y, marker='o', linewidth=2.5, label=f'Группа {g}', color=COLORS[g])
        for j, v in enumerate(y):
            ax.annotate(f'{v:.1f}%', (x[j], v), xytext=(0, 9 if g=='B' else -17),
                        textcoords='offset points', ha='center', color=COLORS[g])
    ax.set_xticks(x, LABELS)
    ax.set_ylim(35, 108)
    ax.set_ylabel('Доля от открытий, %')
    ax.set_title('Сквозная конверсия воронки оплаты ЖКХ')
    ax.legend()
    ax.grid(axis='y', alpha=.2)
    fig.tight_layout()
    fig.savefig(OUTPUT/'01_funnel.png', dpi=180)
    plt.close(fig)

    # сновная метрика: абсолютные уровни, эффект - в подписи
    fig, ax = plt.subplots(figsize=(7, 4.5))
    vals = [m.loc[g,'cr1_4']*100 for g in ['A','B']]
    bars = ax.bar(['Контроль A','Новая форма B'], vals, color=[COLORS[g] for g in ['A','B']], width=.5)
    ax.bar_label(bars, fmt='%.2f%%', padding=5)
    ax.set_ylim(0, 83)
    ax.set_ylabel('Успешных оплат / открытий, %')
    diff = vals[1] - vals[0]
    ax.set_title(f'CR 1→4: эффект B−A = {diff:+.2f} п.п.')
    ax.text(.5, .94, f'95% кластерный bootstrap CI эффекта: [{ci[0]*100:+.2f}; {ci[1]*100:+.2f}] п.п.',
            transform=ax.transAxes, ha='center', va='center', fontsize=10)
    fig.tight_layout()
    fig.savefig(OUTPUT/'02_primary_metric.png', dpi=180)
    plt.close(fig)

    # условные конверсии на каждом переходе
    fig, ax = plt.subplots(figsize=(9, 4.8))
    xs = np.arange(3)
    for j,g in enumerate(['A','B']):
        values = [m.loc[g, f'cr{i}_{i+1}']*100 for i in range(1,4)]
        bars = ax.bar(xs + (j-.5)*.34, values, width=.34, color=COLORS[g], label=g)
        ax.bar_label(bars, labels=[f'{v:.1f}%' for v in values], padding=3, fontsize=9)
    ax.set_xticks(xs, ['Открытие -> реквизиты', 'Реквизиты -> подтверждение', 'Подтверждение -> успех'])
    ax.set_ylabel('Условная конверсия, %')
    ax.set_ylim(0, 110)
    ax.set_title('Конверсии между соседними этапами')
    ax.legend(title='Группа')
    ax.grid(axis='y', alpha=.15)
    fig.tight_layout()
    fig.savefig(OUTPUT/'03_step_conversion.png', dpi=180)
    plt.close(fig)

    # разница на уровне активных пользователей
    fig, ax = plt.subplots(figsize=(6.5,4.4))
    vals = [100*m.loc[g,'user_cr'] for g in ['A','B']]
    bars = ax.bar(['A','B'],vals,width=.45,color=[COLORS[g] for g in ['A','B']])
    ax.bar_label(bars,fmt='%.1f%%',padding=4)
    ax.set_ylim(0, 100)
    ax.set_ylabel('Пользователей с ≥1 успехом / активных, %')
    ax.set_title('Пользовательская конверсия')
    fig.tight_layout()
    fig.savefig(OUTPUT/'04_user_conversion.png',dpi=180)
    plt.close(fig)


def main(path, out):
    global OUTPUT
    OUTPUT = Path(out)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    users, p = clean_data(path)
    m = metrics(p)
    m.to_csv(OUTPUT/'metrics.csv', encoding='utf-8-sig')
    ci = cluster_bootstrap(p)
    z, user_p = user_ztest(p)
    perm_p = permutation_test(p)
    draw_plots(m, p, ci)
    print('\nКлючевые метрики:\n', m[['attempts','users_active','n4','cr1_4','user_cr',
                                         'cr1_2','cr2_3','cr3_4','median_fill_min']].round(4).to_string())
    effect = m.loc['B','cr1_4'] - m.loc['A','cr1_4']
    report = (f'Эффект CR 1→4: {effect*100:+.2f} п.п. '
              f'(относительный: {(m.loc["B","cr1_4"]/m.loc["A","cr1_4"]-1)*100:+.2f}%).\n'
              f'95% кластерный bootstrap CI: [{ci[0]*100:+.2f}; {ci[1]*100:+.2f}] п.п.\n'
              f'Перестановочный тест по пользователям, двусторонний p={perm_p:.6g}.\n'
              f'Пользовательская конверсия, z={z:.3f}, двусторонний p={user_p:.6g}.\n'
              f'Важно: пользовательская CR условна на наличии попытки; гипотеза проверяется '
              f'по пользователям, а не по независимым платежам.\n')
    (OUTPUT/'summary.txt').write_text(report, encoding='utf-8')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--input',
        type=Path,
        default=Path('dannye-dlia-keisa-po-pa-cebbefc3-5b29-4f88-b6d4-3336c88d743f.xlsx')
    )
    parser.add_argument('--output', default='ab_jkh_results')
    args = parser.parse_args()
    main(args.input, args.output)
