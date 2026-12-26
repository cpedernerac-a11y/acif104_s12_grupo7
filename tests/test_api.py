"""Pruebas de integracion contra la API local en ejecucion. Datos ficticios."""
import unittest
import math
import requests

BASE = 'http://127.0.0.1:8000'
PERFIL = dict(COD_GRADO=2, GEN_ALU=1, COD_DEPE=3, RURAL_RBD=0,
              COD_JOR=3, COD_REG_RBD=13, COD_REG_ALU=13, EDAD_ALU=16,
              PROM_GRAL_2024=4.2, ASISTENCIA_2024=65,
              REPROBADO_2024=1, RETIRO_2024=0, TIENE_HISTORIAL_2024=1)

class TestAPI(unittest.TestCase):
    def get(self, path):
        r = requests.get(BASE + path, timeout=60)
        self.assertEqual(r.status_code, 200, r.text)
        return r.json()

    def post(self, path, perfil, status=200):
        r = requests.post(BASE + path, json=perfil, timeout=120)
        self.assertEqual(r.status_code, status, r.text)
        return r.json()

    def test_health(self):
        d = self.get('/health')
        self.assertEqual(d['estado'], 'ok')
        self.assertEqual(d['modelo'], 'MLP_Profunda_Dropout_alto_42')
        self.assertEqual(d['umbral'], .78)

    def test_catalogo(self):
        d = self.get('/catalogo')
        self.assertEqual(len(d), 7)
        for k, v in d.items():
            self.assertIn(str(PERFIL[k]), v)

    def test_prediccion(self):
        d = self.post('/predict', PERFIL)
        self.assertTrue(0 <= d['score'] <= 1)
        self.assertEqual(d['umbral'], .78)
        self.assertEqual(d['alerta'], d['score'] >= .78)
        self.assertFalse(d['score_calibrado'])

    def test_datos_invalidos(self):
        self.post('/predict', dict(PERFIL, ASISTENCIA_2024=150), 422)
        self.post('/predict', dict(PERFIL, TIENE_HISTORIAL_2024=0), 422)

    def test_explicacion(self):
        p = self.post('/predict', PERFIL)
        d = self.post('/explain', PERFIL)
        self.assertAlmostEqual(p['score'], d['score'], places=5)
        self.assertEqual(set(d['contribuciones']), set(PERFIL))
        self.assertTrue(all(math.isfinite(v) for v in d['contribuciones'].values()))
        self.assertLessEqual(abs(d['baseline'] + sum(d['contribuciones'].values()) - d['score']), 1e-5)

    def test_monitoreo(self):
        antes = self.get('/monitor')
        self.post('/predict', PERFIL)
        despues = self.get('/monitor')
        self.assertGreaterEqual(despues['predicciones'], antes['predicciones'] + 1)
        self.assertGreaterEqual(despues['solicitudes'], antes['solicitudes'] + 1)
        self.assertTrue(despues['persistencia'])
        self.assertIn('almacenamiento', despues)

    def test_desvios(self):
        # 30 solicitudes con el mismo perfil: su distribucion difiere del entrenamiento,
        # por lo que el monitoreo debe calcular el PSI y marcar un desvio.
        for _ in range(30):
            self.post('/predict', PERFIL)
        m = self.get('/monitor')
        d = m['desvios']
        self.assertTrue(d['disponible'])
        self.assertIn('score', d['variables'])
        self.assertTrue(all(math.isfinite(v['psi']) for v in d['variables'].values()))
        # Con una base de monitoreo nueva, las solicitudes son casi todas iguales y el desvio debe detectarse.
        if m['predicciones'] <= 40:
            self.assertTrue(d['alerta_desvio'])

if __name__ == '__main__':
    unittest.main(verbosity=2)
