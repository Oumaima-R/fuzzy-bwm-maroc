import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import linprog
import warnings
warnings.filterwarnings('ignore')

# ============================================
# 1. CLASSES ET FONCTIONS PRINCIPALES
# ============================================

class FuzzyTriangular:
    """Nombre flou triangulaire (l, m, u)"""
    def __init__(self, l, m, u):
        self.l = l  # lower
        self.m = m  # middle
        self.u = u  # upper
    
    def __repr__(self):
        return f"({self.l}, {self.m}, {self.u})"
    
    def defuzzify(self, method='centroid'):
        """Déflouification"""
        if method == 'centroid':
            return (self.l + self.m + self.u) / 3
        return self.m

class FuzzyBWM_Solver:
    """Solveur Fuzzy BWM complet"""
    
    def __init__(self):
        self.criteria = []
        self.best_criterion = None
        self.worst_criterion = None
        self.BO_matrix = []  # Best-to-Others
        self.OW_matrix = []  # Others-to-Worst
        self.weights = None
        self.consistency = None
        
        # Échelle de Saaty floue
        self.fuzzy_scales = {
            '1': FuzzyTriangular(1, 1, 1),      # Égal
            '3': FuzzyTriangular(2, 3, 4),      # Modéré
            '5': FuzzyTriangular(4, 5, 6),      # Fort
            '7': FuzzyTriangular(6, 7, 8),      # Très fort
            '9': FuzzyTriangular(8, 9, 9),      # Extrême
            '2': FuzzyTriangular(1, 2, 3),      # Intermédiaire
            '4': FuzzyTriangular(3, 4, 5),
            '6': FuzzyTriangular(5, 6, 7),
            '8': FuzzyTriangular(7, 8, 9)
        }
    
    def add_criteria(self, criteria_list):
        """Ajouter des critères"""
        self.criteria = criteria_list
    
    def set_best_worst(self, best, worst):
        """Définir le meilleur et le pire critère"""
        self.best_criterion = best
        self.worst_criterion = worst
    
    def set_comparisons(self, BO_comparisons, OW_comparisons):
        """Définir les matrices de comparaison"""
        self.BO_matrix = BO_comparisons
        self.OW_matrix = OW_comparisons
    
    def solve(self, alpha=0.5):
        """Résoudre le modèle Fuzzy BWM"""
        n = len(self.criteria)
        
        if not self.BO_matrix or not self.OW_matrix:
            return None, None
        
        # Vérifier la cohérence
        if len(self.BO_matrix) != n or len(self.OW_matrix) != n:
            st.error("Les matrices de comparaison doivent avoir la même taille que le nombre de critères!")
            return None, None
        
        try:
            weights, consistency = self._solve_fuzzy_bwm(alpha)
            self.weights = weights
            self.consistency = consistency
            return weights, consistency
        except Exception as e:
            st.error(f"Erreur lors de la résolution: {e}")
            return None, None
    
    def _solve_fuzzy_bwm(self, alpha):
        """Résolution interne du Fuzzy BWM"""
        n = len(self.criteria)
        
        # Convertir en intervalles alpha-cuts
        BO_intervals = []
        for fuzzy in self.BO_matrix:
            lower = fuzzy.l + alpha * (fuzzy.m - fuzzy.l)
            upper = fuzzy.u - alpha * (fuzzy.u - fuzzy.m)
            BO_intervals.append((lower, upper))
        
        OW_intervals = []
        for fuzzy in self.OW_matrix:
            lower = fuzzy.l + alpha * (fuzzy.m - fuzzy.l)
            upper = fuzzy.u - alpha * (fuzzy.u - fuzzy.m)
            OW_intervals.append((lower, upper))
        
        # Modèle d'optimisation
        c = [1] + [0] * n
        
        # Contrainte: somme des poids = 1
        A_eq = [[0] + [1] * n]
        b_eq = [1]
        
        A_ub = []
        b_ub = []
        
        # Contraintes Best-to-Others
        for j in range(n):
            A_ub.append([-1] + [0] * n)
            A_ub[-1][j+1] = -BO_intervals[j][0]
            b_ub.append(0)
            
            A_ub.append([-1] + [0] * n)
            A_ub[-1][j+1] = BO_intervals[j][1]
            b_ub.append(0)
        
        # Trouver l'index du worst
        worst_idx = self.criteria.index(self.worst_criterion)
        
        # Contraintes Others-to-Worst
        for j in range(n):
            A_ub.append([-1] + [0] * n)
            A_ub[-1][j+1] = 1
            A_ub[-1][worst_idx+1] = -OW_intervals[j][0]
            b_ub.append(0)
            
            A_ub.append([-1] + [0] * n)
            A_ub[-1][j+1] = -1
            A_ub[-1][worst_idx+1] = OW_intervals[j][1]
            b_ub.append(0)
        
        # Bornes
        bounds = [(0, None)] + [(0, 1)] * n
        
        # Résolution
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                     bounds=bounds, method='highs')
        
        if res.success:
            weights = res.x[1:]
            consistency = res.x[0]
            weights = weights / np.sum(weights)
            return weights, consistency
        else:
            raise ValueError("L'optimisation a échoué")

# ============================================
# 2. INTERFACE STREAMLIT
# ============================================

def main():
    st.set_page_config(
        page_title="Fuzzy BWM - Production H₂ Vert Maroc",
        page_icon="🌍",
        layout="wide"
    )
    
    # Titre
    st.title("🌍 Fuzzy BWM pour la Production d'Hydrogène Vert au Maroc")
    st.markdown("**Sélection optimale des sites pour l'énergie solaire et éolienne**")
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        analysis_type = st.radio(
            "Type d'analyse:",
            ["Solaire (PV + H₂)", "Éolien (Wind + H₂)"],
            index=0
        )
        
        st.markdown("---")
        alpha = st.slider(
            "Niveau de confiance (α):",
            min_value=0.0, max_value=1.0, value=0.5, step=0.1
        )
        
        st.markdown("---")
        st.markdown("**ℹ️ À propos**")
        st.markdown("""
        Méthode Fuzzy BWM :
        - Pondération multicritère
        - Gestion de l'incertitude
        - Optimisation linéaire
        """)
    
    # Onglets
    tab1, tab2, tab3 = st.tabs(["1️⃣ Critères", "2️⃣ Comparaisons", "3️⃣ Résultats"])
    
    # Initialiser solveur
    if 'solver' not in st.session_state:
        st.session_state.solver = FuzzyBWM_Solver()
    
    solver = st.session_state.solver
    
    # TAB 1: CRITÈRES
    with tab1:
        st.header("1. Définition des Critères")
        
        # Critères par défaut
        if analysis_type == "Solaire (PV + H₂)":
            default_criteria = [
                "Rayonnement solaire (GHI)",
                "Température",
                "Pente du terrain",
                "Distance zones urbaines",
                "Distance routes",
                "Distance sources d'eau",
                "Distance réseau électrique"
            ]
        else:
            default_criteria = [
                "Vitesse du vent",
                "Température",
                "Pente du terrain",
                "Distance zones urbaines",
                "Distance routes",
                "Distance sources d'eau",
                "Distance réseau électrique"
            ]
        
        # Éditeur
        criteria_input = st.text_area(
            "Liste des critères (un par ligne):",
            value="\n".join(default_criteria),
            height=150
        )
        
        criteria_list = [c.strip() for c in criteria_input.split('\n') if c.strip()]
        solver.add_criteria(criteria_list)
        
        # Sélection Best/Worst
        col1, col2 = st.columns(2)
        
        with col1:
            best_crit = st.selectbox(
                "🎯 **Meilleur critère**:",
                criteria_list,
                index=0
            )
        
        with col2:
            worst_crit = st.selectbox(
                "⚠️ **Pire critère**:",
                criteria_list,
                index=len(criteria_list)-1
            )
        
        solver.set_best_worst(best_crit, worst_crit)
        
        # Résumé
        st.markdown("---")
        st.subheader("📋 Résumé")
        
        df_criteria = pd.DataFrame({
            'Critère': criteria_list,
            'Type': ['Technique', 'Climatique', 'Géographique', 
                    'Socio-économique', 'Accessibilité', 'Ressource', 'Infrastructure'][:len(criteria_list)]
        })
        st.dataframe(df_criteria, use_container_width=True)
    
    # TAB 2: COMPARAISONS
    with tab2:
        st.header("2. Comparaisons Floues")
        
        if not solver.criteria:
            st.warning("⚠️ Définissez d'abord les critères dans l'onglet 1.")
            st.stop()
        
        st.markdown(f"**Comparez chaque critère avec :**")
        st.markdown(f"- 🎯 **{solver.best_criterion}** (Best-to-Others)")
        st.markdown(f"- ⚠️ **{solver.worst_criterion}** (Others-to-Worst)")
        
        # Échelle
        scale_data = {
            'Valeur': ['1', '2', '3', '4', '5', '6', '7', '8', '9'],
            'Signification': ['Égal', 'Faible+', 'Modéré', 'Modéré+', 'Fort', 'Fort+', 'Très fort', 'Très fort+', 'Extrême'],
            'Floû': ['(1,1,1)', '(1,2,3)', '(2,3,4)', '(3,4,5)', '(4,5,6)', '(5,6,7)', '(6,7,8)', '(7,8,9)', '(8,9,9)']
        }
        st.dataframe(pd.DataFrame(scale_data), use_container_width=True)
        
        # Matrice Best-to-Others
        st.subheader(f"📊 {best_crit} vs Autres")
        BO_comparisons = []
        
        for i, criterion in enumerate(solver.criteria):
            if criterion == solver.best_criterion:
                BO_comparisons.append(solver.fuzzy_scales['1'])
                continue
                
            col1, col2 = st.columns([2, 3])
            with col1:
                st.markdown(f"**{criterion}**")
            
            with col2:
                comparison = st.selectbox(
                    f"",
                    list(solver.fuzzy_scales.keys()),
                    key=f"BO_{i}",
                    index=2,
                    label_visibility="collapsed"
                )
                fuzzy_val = solver.fuzzy_scales[comparison]
                BO_comparisons.append(fuzzy_val)
        
        # Matrice Others-to-Worst
        st.subheader(f"📊 Autres vs {worst_crit}")
        OW_comparisons = []
        
        for i, criterion in enumerate(solver.criteria):
            if criterion == solver.worst_criterion:
                OW_comparisons.append(solver.fuzzy_scales['1'])
                continue
                
            col1, col2 = st.columns([2, 3])
            with col1:
                st.markdown(f"**{criterion}**")
            
            with col2:
                comparison = st.selectbox(
                    f"",
                    list(solver.fuzzy_scales.keys()),
                    key=f"OW_{i}",
                    index=2,
                    label_visibility="collapsed"
                )
                fuzzy_val = solver.fuzzy_scales[comparison]
                OW_comparisons.append(fuzzy_val)
        
        solver.set_comparisons(BO_comparisons, OW_comparisons)
        
        # Bouton calcul
        if st.button("🔍 Calculer les poids", type="primary", use_container_width=True):
            with st.spinner("Calcul en cours..."):
                weights, consistency = solver.solve(alpha=alpha)
                
                if weights is not None:
                    st.session_state.weights = weights
                    st.session_state.consistency = consistency
                    st.success("✅ Calcul terminé!")
                else:
                    st.error("❌ Échec du calcul.")
    
    # TAB 3: RÉSULTATS
    with tab3:
        st.header("3. Résultats")
        
        if 'weights' not in st.session_state or solver.weights is None:
            st.warning("⚠️ Calculez d'abord les poids dans l'onglet 2.")
        else:
            weights = st.session_state.weights
            consistency = st.session_state.consistency
            
            # Indicateurs
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Indice de cohérence", f"{consistency:.4f}")
            with col2:
                status = "✅ Acceptable" if consistency < 0.2 else "⚠️ À vérifier"
                st.metric("Statut", status)
            
            # Table des poids
            results_df = pd.DataFrame({
                'Critère': solver.criteria,
                'Poids': weights,
                '%': weights * 100
            })
            results_df = results_df.sort_values('Poids', ascending=False)
            
            st.dataframe(
                results_df.style.format({
                    'Poids': '{:.4f}',
                    '%': '{:.2f}%'
                }).bar(subset=['Poids'], color='#5fba7d'),
                use_container_width=True
            )
            
            # Graphiques
            col1, col2 = st.columns(2)
            
            with col1:
                fig_bar = go.Figure(data=[
                    go.Bar(
                        x=results_df['Critère'],
                        y=results_df['%'],
                        marker_color='#5fba7d'
                    )
                ])
                fig_bar.update_layout(
                    title="Distribution des poids",
                    height=400
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            
            with col2:
                fig_pie = go.Figure(data=[go.Pie(
                    labels=results_df['Critère'],
                    values=results_df['Poids'],
                    hole=0.3
                )])
                fig_pie.update_layout(
                    title="Répartition des poids",
                    height=400
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            # Export
            st.markdown("---")
            st.subheader("💾 Export")
            
            # CSV
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Télécharger CSV",
                data=csv,
                file_name="fuzzy_bwm_resultats.csv",
                mime="text/csv"
            )

# ============================================
# EXÉCUTION
# ============================================

if __name__ == "__main__":
    main()