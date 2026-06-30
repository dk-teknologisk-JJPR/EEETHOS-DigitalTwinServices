# -*- coding: utf-8 -*-
"""
Created on Tue Mar  4 09:51:35 2025

@author: JJPR
"""

import CoolProp.CoolProp as CP
from CoolProp.HumidAirProp import HAPropsSI
from scipy.optimize import fsolve, least_squares, NonlinearConstraint
import matplotlib.pyplot as plt
import math
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
# from NewtonSolver import NewSolver

from tqdm import tqdm

class SystemModel:
    def __init__(self, inputs):
        self.FluidProperties = None
        self.THplot = None
        self.outputs={}
        
        self.inputs = self.Input_Standardizer(inputs)
        self.reference = {}
        
    def Input_Standardizer(self,inputs):

        inputs_STD = {
            'f_heatloss_steam': inputs['HLF_W_CP_-'], #, -
            'eta_is_steam': inputs['IE_W_CP_-'], # , -     
            'T_low': inputs['T_W_BOT_degC'], #, C
            'T_W_TOP_degC': inputs['T_W_TOP_degC'], # , C
            'dT_inj': 10, # , K
            'T_steam_SC': inputs['T_W_SC_degC'], # , C
            'num_injections':  1,# , -
            
            'f_heatloss_HTHPtop': inputs['HLF_HC_TOP_CP_-'], # , -  
            'f_heatloss_HTHPbot': inputs['HLF_HC_BOT_CP_-'], # '', -
            'eta_is_HTHPtop': inputs['IE_HC_TOP_CP_-'], # , -
            'eta_is_HTHPbot': inputs['IE_HC_BOT_CP_-'], # , -
            'dT_pp_cond_HTHP': inputs['DT_PP_CD_K'], # , K
            'dT_pp_cascaHX_HTHP': inputs['DT_PP_IC_K'], # , K
            'dT_pp_evap_HTHP': inputs['DT_PP_EVP_K'], # , K
            'dT_pp_SHX': inputs['DT_PP_SRC_K'], # , K
            'dT_pp_dryer': inputs['DT_PP_DRY_K'], # , K
            'dT_superheat_HTHPtop': inputs['DT_HC_TOP_SGHX_K'], # , K
            'dT_superheat_HTHPbot': inputs['DT_HC_BOT_SGHX_K'], # , K
            'epsilon_IHX_HTHPtop': inputs['EHX_HC_TOP_IC_-'], # , -
            'epsilon_IHX_HTHPbot': inputs['EHX_HC_BOT_IC_-'], # , -
            'dT_sc_HTHPtop': inputs['DT_HC_TOP_SC_K'], # , K
            'dT_sc_HTHPbot': inputs['DT_HC_BOT_SC_K'], # , K
            
            'Wet_frac_RecMat_dryer_in': inputs['MC_RAP_IN_DRY_-'], # , -
            'T_RecMat_dryer_in': inputs['T_RAP_IN_DRY_degC'], # , C
            'T_RecMat_dryer_out': inputs['T_RAP_OUT_DRY_degC'], # , C
            'm_dot_RecMat_dryer': inputs['MF_RAP_IN_DRY_TonPh'],# , T/hr 
            'cp_RecMat_dryer_dry': inputs['CHP_RAP_IN_DRY_kJPkgK'], # , kJ/kgK
            'dT_pp_steamSink': inputs['DT_W_PP_CD_K'], # , K
            'Q_dot_source_ext': inputs['Q_IN_ESRC_kW'], # , kW
            
            'epsilon_HR_HX':inputs['epsilon_HR_HX'], #0.01
            'W_air_LTsteamSink_in':inputs['W_air_LTsteamSink_in'],
            'm_dot_frac_dryer':inputs['m_dot_frac_dryer']
            
                  }
        max_key_len = max(len(key) for key in inputs_STD.keys())

        for key, value in inputs_STD.items():
            print(f"{key:<{max_key_len}} : {value}")
        return inputs_STD
        
    def Output_Standardizer(self):
        
        outputs_STD = {
                        # '' :'states_steam': states_steam,
                        'Q_W_HP_KW': self.outputs['Q_dot_steam_sink'][0],
                        # '' :'Q_dot_source_steam': [m_dot10*(h1-h10)/1000,m_dot10*(h11-h10)/1000, 0],
                        # '' :'T_evap_HTHPbot':T_evap_HTHPbot,
                        # '' :'m_dot_MVR_inlet': m_dot2,
                        # '' :'m_dot3': m_dot3,
                        # '' :'m_dot9': m_dot9,
                        'states_HTHPtop':self.outputs['states_HTHPtop'],
                        'states_HTHPbot':self.outputs['states_HTHPbot'],
                        'Q_HC_HP_KW': self.outputs['Q_dot_sink_HTHPtop'][0],
                        # '' :'Q_dot_sink_HTHPbot': Q_dot_sink_HTHPbot,
                        # '' :'Q_dot_source_HTHPtop': Q_dot_source_HTHPtop,
                        # '' :'Q_dot_source_HTHPbot': Q_dot_source_HTHPbot,
                        # '' :'Q_dot_steamSource': Q_dot_steam_evap/1000,
                        # '' :'Tdp_Dair_dryer_out': Tdp_Dair_dryer_out,
                        'COP_HC_HP_-': self.outputs['COP_HTHP'],
                        'COP_W_HP_-': self.outputs['COP_steam'],
                        'COP_SYS_-' : self.outputs['COP_sys'],
                        # '' :'m_dot_dryer_water': m_dot_dryer_water,
                        # '' :'m_dot_Dair_humDryer':m_dot_Dair_humDryer,
                        # '' :'m_dot_Dair_dryDryer':m_dot_Dair_dryDryer,
                        # '' :'m_dot_HPsource_water_out': m_dot_HPsource_water_out,
                        # '' :'PR_steam': PR_steam,
                        # '' :'PR_steam_perStage': PR_steam_perStage,
                        # '' :'PR_HTHPtop': PR_HTHPtop,
                        # '' :'PR_HTHPbot': PR_HTHPbot,
                        # '' :'PR_HTHP': PR_HTHP,
                        # '' :'Q_dot_HPsource_air_i': Q_dot_HPsource_air_i,
                        # '' :'T_air_source': [T_air_humDryer_out, Tdp_Dair_dryer_out, T_HTHPsource_out],
                        # '' :'Q_dot_RecMat_Dryer_array':[(Q_dot_air_dryer)/1000,Q_dot_air_humDryer/1000 ,0],
                        # '' :'T_RecMat_Dryer_array':[T_RecMat_dryer_out,T_RecMat_dryDryer_in,T_RecMat_dryer_in],
                        # '' :'Q_dot_air_Dryer_array': [Q_dot_air_dryer/1000,Q_dot_air_humDryer/1000,0],#Q_dot_Dryer_array,
                        # '' :'T_air_Dryer_array': [T_air_HTsteamSink_out, T_air_humDryer_in, T_air_humDryer_out],#T_air_Dryer_array,
                        # '' :'Q_dot_air_steamSink_array': [(Q_dot_air_LTsteamSink+Q_dot_air_HTsteamSink)/1000,Q_dot_air_LTsteamSink/1000,0],#Q_dot_Dryer_array,
                        # '' :'T_air_steamSink_array': [T_air_HTsteamSink_out, T_air_LTsteamSink_out, T_air_LTsteamSink_in],#T_air_Dryer_array,
                        # '' :'T_HTHPsource_out_i':T_HPsource_air_i,
                        # '' :'T_RecMat_Dryer_out':T_RecMat_dryer_out,
                        # '' :'Q_dot_steamSink':m_dot3*(h3-h5)/1000 + m_dot9*(h75-h9)/1000,
                        # '' :'Q_dot_dryer':(Q_dot_air_dryer)/1000,
                        # '' :'W_dot_tot': (W_dot_steam+W_dot_HTHPtop + W_dot_HTHPbot)/1000,
                        # '' :'Q_dot_evap_HTHPbot':Q_dot_evap_HTHPbot/1000,
                        # '' :'Q_dot_HPsource_water_uTdp':Q_dot_HPsource_water_uTdp/1000,
                        # '' :'R_Dair_humDryer_in':R_Dair_LTsteamSink_out,
                        # '' :'W_air_humDryer_out':W_air_humDryer_out,
                        # '' :'W_air_humDryer_in':W_air_humDryer_in,
                        # '' :'W_air_humDryer_perDif':(W_air_humDryer_out-W_air_humDryer_in)/W_air_humDryer_in*100,
                        # '' :'X_dh_humDryer': h_Dair_humDryer_in - h_Dair_humDryer_out,
                        # '' :'Q_dot_humDryer':Q_dot_humDryer/1000,
                        # '' :'Q_dot_dryDryer':Q_dot_air_dryDryer/1000,
                        # '' :'T_air_Dryer_out': T_air_humDryer_out,
                        # '' :'T_air_Dryer_in_humidSection': T_air_humDryer_in,
                        # '' :'T_air_Dryer_in_drySection': T_air_HTsteamSink_out,
                        'W_W_HP_KW' :self.outputs['W_dot_steam']/1000,
                        'W_HC_HP_KW' :self.outputs['W_dot_HTHPtop + W_dot_HTHPbot']/1000
                        }
        return outputs_STD
    
    def SetRefrigerant(self,ref = None):
        """Set the refrigerant used for thermophysical state calculations"""

        self.FluidProperties = CP.AbstractState("HEOS", ref)
    
        
    def plot_QT(self):
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
        
        num_injections = self.inputs['num_injections']
        
        T_source_steam = [self.outputs['states_steam']['T1'],
                          self.outputs['states_steam']['T11'],
                          self.outputs['states_steam']['T10']]
        T_sink_steam = [self.outputs['states_steam']['T3.' + str(num_injections)],
                        self.outputs['states_steam']['T4'],
                        self.outputs['states_steam']['T5'],
                        self.outputs['states_steam']['T7.5'],
                        self.outputs['states_steam']['T8'],
                        self.outputs['states_steam']['T9']]
    
        T_source_HTHPtop = [self.outputs['states_HTHPtop']['T9'],
                            self.outputs['states_HTHPtop']['T8'],
                            self.outputs['states_HTHPtop']['T7']]
        
        T_source_HTHPbot = [self.outputs['states_HTHPbot']['T9'],
                            self.outputs['states_HTHPbot']['T8'],
                            self.outputs['states_HTHPbot']['T7']]
        
        T_sink_HTHPtop = [self.outputs['states_HTHPtop']['T2'],
                          self.outputs['states_HTHPtop']['T3'],
                          self.outputs['states_HTHPtop']['T4'],
                          self.outputs['states_HTHPtop']['T5']]
        
        T_sink_HTHPbot = [self.outputs['states_HTHPbot']['T2'],
                          self.outputs['states_HTHPbot']['T3'],
                          self.outputs['states_HTHPbot']['T4'],
                          self.outputs['states_HTHPbot']['T5']]
        
        Q_dot_sink_HTHPbot_water = [0, self.outputs['Q_dot_sink_HTHPbot'][0]]
        T_sink_HTHPbot_water = self.outputs['T_sink_HTHPbot']
        Q_dot_source_HTHPbot_water = [self.outputs['Q_dot_source_HTHPbot'][0], 0]
        T_source_HTHPbot_water = self.outputs['T_source_HTHPbot']
        
        ref_name_top = 'R601a'
        ref_name_bot = 'R600a'
        
        colors = ['#d95f02', '#7570b3', '#e7298a', '#66a61e', '#e6ab02']
        
        # Create subplots
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=('', '', ''),
            horizontal_spacing=0.08
        )
        
        # Subplot 1
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_steam_sink'],
                y=T_sink_steam,
                mode='lines+markers',
                name='Water / Steam HTHP sink',
                line=dict(color=colors[0]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_air_steamSink_array'],
                y=self.outputs['T_air_steamSink_array'],
                mode='lines+markers',
                name='Air / Steam sink',
                line=dict(color=colors[1]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=1
        )
        
        # Subplot 2
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_source_steam'],
                y=T_source_steam,
                mode='lines+markers',
                name='Water / Steam HTHP source',
                line=dict(color=colors[0]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_sink_HTHPbot'],
                y=T_sink_HTHPbot,
                mode='lines+markers',
                name=f'{ref_name_bot} / HTHP bot sink',
                line=dict(color=colors[2]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_source_HTHPtop'],
                y=T_source_HTHPtop,
                mode='lines+markers',
                name=f'{ref_name_top} / HTHP top source',
                line=dict(color=colors[3], dash='dash'),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_sink_HTHPtop'],
                y=T_sink_HTHPtop,
                mode='lines+markers',
                name=f'{ref_name_top} / HTHP top sink',
                line=dict(color=colors[3]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_source_HTHPbot'],
                y=T_source_HTHPbot,
                mode='lines+markers',
                name=f'{ref_name_bot} / HTHP bot source',
                line=dict(color=colors[2]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_HPsource_air_i'],
                y=self.outputs['T_HTHPsource_out_i'],
                mode='lines+markers',
                name='Air / HTHP bot source',
                line=dict(color=colors[1]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=Q_dot_sink_HTHPbot_water,
                y=T_sink_HTHPbot_water,
                mode='lines+markers',
                name='Water / Intermediate circuit',
                line=dict(color='blue', dash='dot'),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Scatter(
                x=Q_dot_source_HTHPbot_water,
                y=T_source_HTHPbot_water,
                mode='lines+markers',
                name='Water / Source circuit',
                line=dict(color='blue', dash='dashdot'),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=2
        )
        
        # Subplot 3
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_air_Dryer_array'],
                y=self.outputs['T_air_Dryer_array'],
                mode='lines+markers',
                name='Air / Dryer',
                line=dict(color=colors[1]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=3
        )
        
        fig.add_trace(
            go.Scatter(
                x=self.outputs['Q_dot_RecMat_Dryer_array'],
                y=self.outputs['T_RecMat_Dryer_array'],
                mode='lines+markers',
                name='Recycling materials / Dryer',
                line=dict(color=colors[4]),
                marker=dict(size=6),
                hovertemplate='Q: %{x:.2f} kW<br>T: %{y:.2f} °C<extra></extra>'
            ),
            row=1, col=3
        )
        
        # Update axes
        fig.update_xaxes(title_text="Heat transfer, kW", row=1, col=1)
        fig.update_xaxes(title_text="Heat transfer, kW", row=1, col=2)
        fig.update_xaxes(title_text="Heat transfer, kW", row=1, col=3)
        
        fig.update_yaxes(
            title_text="Temperature, °C",
            range=[-10, 230],
            dtick=50,
            minor=dict(dtick=10, showgrid=True, gridcolor='rgb(230, 230, 230)'),
            showgrid=True,
            gridcolor='rgb(179, 179, 179)',
            row=1, col=1
        )
        
        fig.update_yaxes(
            range=[-10, 230],
            dtick=50,
            minor=dict(dtick=10, showgrid=True, gridcolor='rgb(230, 230, 230)'),
            showgrid=True,
            gridcolor='rgb(179, 179, 179)',
            row=1, col=2
        )
        
        fig.update_yaxes(
            range=[-10, 230],
            dtick=50,
            minor=dict(dtick=10, showgrid=True, gridcolor='rgb(230, 230, 230)'),
            showgrid=True,
            gridcolor='rgb(179, 179, 179)',
            row=1, col=3
        )
        
        # Update layout
        fig.update_layout(
            width=1500,
            height=650,
            plot_bgcolor='white',
            hovermode='closest',
            legend=dict(
                bgcolor='white',
                bordercolor='black',
                borderwidth=1
            )
        )
        
        # Save and show
        fig.write_html('TQ_diagram_newLayout.html')
        fig.show()

            
        def plot_PH(self):
            
            import CoolProp
            from CoolProp.Plots import PropertyPlot
            from CoolProp.Plots import StateContainer
    
            cycle_states = StateContainer()
            
            i,j,k=[0,0,0]
            
            
            for p, state_name in enumerate(self.outputs['states_steam'].keys()):
                if state_name[0] == 'h':
                    cycle_states[i,'H'] = self.outputs['states_steam'][state_name]
                    i+=1
                elif state_name[0] == 'p':
                    cycle_states[j,'P'] = self.outputs['states_steam'][state_name]
                    j+=1
                elif state_name[0] == 'T':
                    cycle_states[k,'T'] = self.outputs['states_steam'][state_name]+273.15
                    k+=1
            
            kwargs={'figure':plt.figure(figsize=(4,3))}
            plot = PropertyPlot('HEOS::R718', 'PH', unit_system='EUR', tp_limits='ACHP', **kwargs)
            plot._set_axis_limits([0,3500*1e3,0,300*1e5])
            plot.calc_isolines(CoolProp.iQ, num=11)
            plot.calc_isolines(CoolProp.iT, num=25)
            plot.calc_isolines(CoolProp.iSmass, num=30)
            plot.draw_process(cycle_states)
            plot.title("R718")
            plot.savefig('R718_PH.svg', format='svg', bbox_inches='tight')
            plot.show()
            
            cycle_states_top = StateContainer()
            cycle_states_bot = StateContainer()
            
            i,j,k=[0,0,0]
            for state_name in self.outputs['states_HTHPtop'].keys():
                if state_name[0] == 'h':
                    cycle_states_top[i,'H'] = self.outputs['states_HTHPtop'][state_name]
                    i+=1
                elif state_name[0] == 'p':
                    cycle_states_top[j,'P'] = self.outputs['states_HTHPtop'][state_name]
                    j+=1
                elif state_name[0] == 'T':
                    cycle_states_top[k,'T'] = self.outputs['states_HTHPtop'][state_name]+273.15
                    k+=1
                    
            i,j,k=[0,0,0]
            for state_name in self.outputs['states_HTHPbot'].keys():
                if state_name[0] == 'h':
                    cycle_states_bot[i,'H'] = self.outputs['states_HTHPbot'][state_name]
                    i+=1
                elif state_name[0] == 'p':
                    cycle_states_bot[j,'P'] = self.outputs['states_HTHPbot'][state_name]
                    j+=1
                elif state_name[0] == 'T':
                    cycle_states_bot[k,'T'] = self.outputs['states_HTHPbot'][state_name]+273.15
                    k+=1
            
            ref_name_top = 'R601a'# self.inputs['ref_name_HTHPtop']
            ref_name_bot = 'R600a'# self.inputs['ref_name_HTHPbot']
            
            if ref_name_top == ref_name_bot:
                plot = PropertyPlot('HEOS::'+ref_name_bot, 'PH', unit_system='EUR', tp_limits='ACHP')
                plot.calc_isolines(CoolProp.iQ, num=11)
                plot.calc_isolines(CoolProp.iT, num=15)
                plot.calc_isolines(CoolProp.iSmass, num=30)
                plot.draw_process(cycle_states_top)
                plot.draw_process(cycle_states_bot)
                plot.title(ref_name_bot)
                plot.savefig('Top_Bot_PH.svg', format='svg', bbox_inches='tight')
                plot.show()
            else:
                kwargs={'figure':plt.figure(figsize=(4,3))}
                plot = PropertyPlot('HEOS::'+ref_name_top, 'PH', unit_system='EUR', tp_limits='ACHP', **kwargs)
                plot.calc_isolines(CoolProp.iQ, num=11)
                plot.calc_isolines(CoolProp.iT, num=15)
                plot.calc_isolines(CoolProp.iSmass, num=30)
                plot.draw_process(cycle_states_top)
                plot.title("Top cycle / "+ref_name_top)
                plot.savefig(ref_name_top+'_PH_top.svg', format='svg', bbox_inches='tight')
                plot._set_axis_limits([-200*1e3,700*1e3,0,60*1e5])
                plot.show()
                kwargs={'figure':plt.figure(figsize=(4,3))}
                plot = PropertyPlot('HEOS::'+ref_name_bot, 'PH', unit_system='EUR', tp_limits='ACHP', **kwargs)
                plot.calc_isolines(CoolProp.iQ, num=11)
                plot.calc_isolines(CoolProp.iT, num=15)
                plot.calc_isolines(CoolProp.iSmass, num=30)
                plot.draw_process(cycle_states_bot)
                plot.title("Bottom cycle / "+ref_name_bot)
                plot._set_axis_limits([0,1000*1e3,0,60*1e5])
                plot.savefig(ref_name_bot+'_PH_bot.svg', format='svg', bbox_inches='tight')
                plot.show()
            
    def SRM_CompModel(self,n, Te, Tc, Ql):
        """SRM Compressor model
        Bounds of each input variable of the model:

        Motor Speed: 1560 – 3750 rpm
        Evaporator temperature (TE): 120 – 130 C
        Condenser temperature (TC): 180 – 200 C
        Liquid flow injected: 10 – 50 lpm, saturated liquid at TC 
        Superheat at inlet: 1  C
        """
        
        def PolyModel(Xi,Coefs, Exps):
            return np.dot(Coefs,np.stack((Xi[0]**Exps[0],Xi[1]**Exps[1],
                                          Xi[2]**Exps[2],Xi[3]**Exps[3],
                                          Xi[4]**Exps[4],Xi[5]**Exps[5],
                                          Xi[6]**Exps[6],Xi[7]**Exps[7],
                                          Xi[8]**Exps[8],Xi[9]**Exps[9],
                                          Xi[10]**Exps[10],Xi[11]**Exps[11]),axis=-1))
            
        Coefs_etaV =  [-0.096273096,-6.338325193,-19.94038734,-0.745485027,
                        -2.303794382,0.114547847,0.381065343,-9.62319641,
                        -0.001379632,7.6032109,-0.104083241,-1.27E-01,
                        2.390337029,0.505232578,76.10531137]
        
        Exps_etaV =  [0.393873327,0.440729705,0.328047741,0.13857155	
                       ,0.334582603,0.221418936,0.210325026,0.058227604	
                       ,0.408323744,0.253715332,0.303778652,0.472225496	
                       ,0.149976963,0.360344216,0.005248515]
        
        Coefs_etaIs =  [60.49158639,-34.05612359,-61.94687585,-2.742802633	
                        ,6.336650434,-0.000766912,0.727828221,-0.002770274,
                        -2.518685489,83.79219959,-30.87657327,-1.123556662
                        ,1.405604399,2.791840279,-0.054120501]
        
        Exps_etaIs =  [0.004536572,0.475327334,0.407120321,0.250244881,
                       0.486963118,0.430504118,0.156898124,0.418041856,
                       0.122019337,0.226068583,0.009032677,0.457809036,
                       0.213163721,0.319271292,0.415419477]
        
        Te=Te+273.15
        Tc=Tc+273.15
        
        Xi = [n, Te, Tc, Ql, n*Te,n*Tc,n*Ql,Te*Tc,Te*Ql,Tc*Ql]

        etaIs = PolyModel(Xi, Coefs_etaIs, Exps_etaIs)
        etaV = PolyModel(Xi, Coefs_etaV, Exps_etaV)
        self.outputs.update({"SRM_etaIs_etaV":[Exps_etaIs, Exps_etaV]})
        #return etaIs, etaV
    
    def LorenzEfficiency(self):
        def LMTD (dT1,dT2):
            return (dT1-dT2)/math.log((dT1+273.15)/(dT2+273.15))
        
        T_mean_H_HTHP = LMTD(self.outputs['states_steam']['T1'], self.outputs['states_steam']['T10'])
        T_mean_H_HTHP_and_SteamHP = LMTD(self.outputs['T_air_steamSink_array'][0],self.outputs['T_air_steamSink_array'][-1])
        
        T_mean_C = LMTD(self.outputs['T_HTHPsource_out_i'][0], self.outputs['T_HTHPsource_out_i'][-1])
        
        
        COP_Lorenz_HTHP = T_mean_H_HTHP/(T_mean_H_HTHP-T_mean_C)
        COP_Lorenz_HTHP_and_SteamHP = T_mean_H_HTHP_and_SteamHP/(T_mean_H_HTHP_and_SteamHP-T_mean_C)
        LorenzEff_HTHP = self.outputs['COP_HTHP']/COP_Lorenz_HTHP
        LorenzEff_HTHP_and_SteamHP = self.outputs['COP_sys']/COP_Lorenz_HTHP_and_SteamHP
        self.outputs.update({"LorenzEff_HTHP":LorenzEff_HTHP})
        self.outputs.update({"LorenzEff_HTHP_and_SteamHP":LorenzEff_HTHP_and_SteamHP})

    def single_stage_HPmodel(self,
                   ref_name: str = "",
                   T_cond : float = 0,
                   T_evap: float = 0,
                   p_cond : float = 0,
                   p_evap: float = 0,
                   f_heatloss: float = 0,
                   eta_is: float = 0,
                   dT_superheat: float = 0,
                   epsilon_IHX: float = 0,
                   dT_sc: float = 0,
                   Q_dot_sink_HTHP: float = 0,
                   ):

        states = {}
        self.SetRefrigerant(ref = ref_name)
        "State point 3 / HTHP"
        self.FluidProperties.update(CP.QT_INPUTS,1,T_cond+273.15)
        h3 = self.FluidProperties.hmass()
        p3 = self.FluidProperties.p()
        T3 = T_cond
        
        "State point 4 / HTHP"
        self.FluidProperties.update(CP.QT_INPUTS,0,T_cond+273.15)
        h4 = self.FluidProperties.hmass()
        p4 = p3
        T4 = T_cond
        
        "State point 5 / HTHP"
        T5 = T4-dT_sc #T9 + dT_cond_pp
        p5 = p4
        self.FluidProperties.update(CP.PT_INPUTS,p5,T5+273.15)
        h5 = self.FluidProperties.hmass()
        
        "State point 1 / HTHP"
        T8 = T_evap
        T9 = T8 + dT_superheat
        T1 = epsilon_IHX*(T5-T9)+T9
        
        p1 = p_evap 
        
        self.FluidProperties.update(CP.PT_INPUTS,p1,T1+273.15)
        h1 = self.FluidProperties.hmass()
        s1 = self.FluidProperties.smass()
        
        "State point 2 / HTHP"
        p2 = p_cond
        
        self.FluidProperties.update(CP.PSmass_INPUTS,p2,s1)
        h_s2 = self.FluidProperties.hmass()
        
        h_w2 = (h_s2-h1)/eta_is + h1
        h2 = h_w2 - f_heatloss * (h_w2 - h1)
        
        self.FluidProperties.update(CP.HmassP_INPUTS,h2,p2)
        T2 = self.FluidProperties.T()-273.15
        
        "State point 8 / HTHP"
        self.FluidProperties.update(CP.QT_INPUTS,1,T_evap+273.15)
        h8 = self.FluidProperties.hmass()
        p8 = self.FluidProperties.p()
        
        
        "State point 9 / HTHP"
        self.FluidProperties.update(CP.PT_INPUTS,p8,T9+273.15)
        h9 = self.FluidProperties.hmass()
        p9 = p8
        
        "State point 6 / HTHP"
        h6 = h5 - (h1 - h9)
        self.FluidProperties.update(CP.HmassP_INPUTS,h6,p3)
        T6 = self.FluidProperties.T()-273.15
        p6 = p5
        
        
        "State point 7 / HTHP"
        self.FluidProperties.update(CP.HmassP_INPUTS,h6,p1)
        T7 = self.FluidProperties.T()-273.15
        h7 = self.FluidProperties.hmass()
        p7 = p1
        
        m_dot = Q_dot_sink_HTHP /(h2 - h5)
        Q_dot_evap = m_dot * (h9 - h7)
        W_dot = m_dot * (h2- h1)
        PR_HTHP = p2/p1
        
        "States of the cycle"
        states.update({'h1': h1,'T1': T1,'p1': p1,
                       'h2': h2,'T2': T2,'p2': p2,
                       'h3': h3,'T3': T3,'p3': p3,
                       'h4': h4,'T4': T4,'p4': p4,
                       'h5': h5,'T5': T5,'p5': p5,
                       'h6': h6,'T6': T6,'p6': p6,
                       'h7': h7,'T7': T7,'p7': p7,
                       'h8': h8,'T8': T8,'p8': p8,
                       'h9': h9,'T9': T9,'p9': p9,
                       'h10': h1-1e-5,'T10': T1-1e-5,'p10': p1-1e-5,
                       })

        
        Q_dot_HTHP_sink = [m_dot*(h2-h5)/1000, m_dot*(h3-h5)/1000, m_dot*(h4-h5)/1000, 0]
        Q_dot_HTHP_source = [m_dot*(h9-h7)/1000, m_dot*(h8-h7)/1000, 0]
        return Q_dot_evap, W_dot, states, PR_HTHP, Q_dot_HTHP_sink, Q_dot_HTHP_source, m_dot
    
    def HX_AirCooling (self, m_dot_Dair: float=0,
                       T_air_in: float=0,
                       Q_dot_HX_calc: float=0,
                       h_Dair_in: float=0,
                       W_air_in: int=0,
                       n_disc_HX: int=0,
                       ):
        
        self.SetRefrigerant(ref = 'water')
        def Discretization(T_air_out):                
            dT = (T_air_in-T_air_out)/n_disc_HX
            h_i = None
            W_i = None
            h_i = None
            T_i = None
            Q_dot_HX_array = []
            T_i_array=[]
            W_i_array=[]
            Q_dot_HX = 0
            Q_dot_water = 0
            for i in range(n_disc_HX):
                if i ==0:
                    h_i0 = h_Dair_in
                    W_i0 = W_air_in
                    T_i0 = T_air_in
                    T_i = T_i0 - dT
                    T_i_array.append(T_i0)
                    W_i_array.append(W_i0)
                    Q_dot_HX_array.append(0)
                else:
                    
                    h_i0 = h_i
                    W_i0=W_i
                    T_i0=T_i
                    T_i = T_i0 - dT
                T_i_array.append(T_i)
                Tdp_i = HAPropsSI('Tdp','T',T_i+273.15,'P',101325,'W',W_i0)-273.15
                
                if T_i<=Tdp_i: # Condensation path
                    h_i = HAPropsSI('H','T',T_i+273.15,'P',101325,'R',1)
                    W_i = HAPropsSI('W','T',T_i+273.15,'P',101325,'R',1)
                    self.FluidProperties.update(CP.PT_INPUTS, 101325, T_i0+273.15)
                    h_water_i0 = self.FluidProperties.hmass()
                    self.FluidProperties.update(CP.PT_INPUTS, 101325, T_i+273.15)
                    h_water_i = self.FluidProperties.hmass()
                    Q_dot_HX += m_dot_Dair*((h_i0 - h_i) - (W_i0 - W_i)*h_water_i)
                     
                    m_dot_water = m_dot_Dair*(W_i0 - W_i)
                    Q_dot_water += m_dot_water* (h_water_i0-h_water_i)
                    Q_dot_HX_array.append((Q_dot_HX + Q_dot_water)/1000)
                    
                else:
                    W_i = W_i0
                    h_i = HAPropsSI('H','T',T_i+273.15,'P',101325,'W',W_i)
                    Q_dot_HX += m_dot_Dair*(h_i0 - h_i)
                    Q_dot_HX_array.append(Q_dot_HX/1000)
                W_i_array.append(W_i)
                
            self.reference.update({'h_i': h_i})
            self.reference.update({'Tdp_i': Tdp_i})
            self.reference.update({'W_i': W_i})
            self.reference.update({'Q_dot_HX': Q_dot_HX})
            self.reference.update({'Q_dot_HX_array': Q_dot_HX_array})
            self.reference.update({'T_i_array': T_i_array})
            self.reference.update({'W_i_array': W_i_array})
            
            res = (Q_dot_HX-Q_dot_HX_calc)/Q_dot_HX_calc
            return res
        
        T_air_out = fsolve(Discretization, T_air_in-0.1)[0]
        res = Discretization(T_air_out)
        #print(f'Residual HX_AirCooling: {res}')
        return T_air_out
    
    def calc_UA_values(self):
        
        def LMTD (dT1,dT2):
            return (dT1-dT2)/math.log(dT1/dT2)
        
        try:
            LMTD_HTsteamSink = LMTD((self.outputs['states_steam']['T4']-self.outputs['T_air_steamSink_array'][0]),(self.outputs['states_steam']['T4']-self.outputs['T_air_steamSink_array'][1]))
            UA_HTsteamSink = (self.outputs['Q_dot_steam_sink'][1]-self.outputs['Q_dot_steam_sink'][2])/LMTD_HTsteamSink
        except:
            UA_HTsteamSink = None
        try:
            LMTD_LTsteamSink = LMTD((self.outputs['states_steam']['T6']-self.outputs['T_air_steamSink_array'][1]),(self.outputs['states_steam']['T6']-self.outputs['T_air_steamSink_array'][2]))
            UA_LTsteamSink = (self.outputs['Q_dot_steam_sink'][3])/LMTD_LTsteamSink
        except:
            UA_LTsteamSink = None
        try:
            LMTD_dryer = LMTD((self.outputs['T_air_Dryer_array'][0]-self.outputs['T_RecMat_Dryer_array'][0]),(self.outputs['T_air_Dryer_array'][2]-self.outputs['T_RecMat_Dryer_array'][2]))
            UA_dryer = (self.outputs['Q_dot_RecMat_Dryer_array'][0])/LMTD_dryer
        except:
            UA_dryer = None
        try:
            LMTD_HTHPevap = LMTD((self.outputs['T_HTHPsource_out_i'][0]-self.outputs['states_HTHPbot']['T8']),(self.outputs['T_HTHPsource_out_i'][-1]-self.outputs['states_HTHPbot']['T8']))
            UA_HTHPevap = (self.outputs['Q_dot_source_HTHPbot'][0])/LMTD_HTHPevap
        except:
            UA_HTHPevap = None
        try:
            LMTD_HTHPcasc = LMTD((self.outputs['states_HTHPbot']['T2']-self.outputs['states_HTHPtop']['T8']),(self.outputs['states_HTHPbot']['T5']-self.outputs['states_HTHPtop']['T8']))
            UA_HTHPcasc = (self.outputs['Q_dot_sink_HTHPbot'][0])/LMTD_HTHPcasc
        except:
            UA_HTHPcasc = None
        try:
            LMTD_HTHPcond = LMTD((self.outputs['states_HTHPtop']['T2']-self.outputs['states_steam']['T1']),(self.outputs['states_HTHPtop']['T5']-self.outputs['states_steam']['T10']))
            UA_HTHPcond = (self.outputs['Q_dot_sink_HTHPtop'][0])/LMTD_HTHPcond
        except:
            UA_HTHPcond = None
        
        UA_values = {'HTsteamSink':UA_HTsteamSink,
                     'LTsteamSink':UA_LTsteamSink,
                     'Dryer': UA_dryer,
                     'HTHPevap': UA_HTHPevap,
                     'HTHPcasc': UA_HTHPcasc,
                     'HTHPcond': UA_HTHPcond,
                     
                  }

        return UA_values
        
    def model(self, guess_values):
        """
        Model function that returns residuals.
        Now returns 5 residuals (original formulation).
        """
        m_dot1, m_dot_inj_total, T_air_LTsteamSink_in, m_dot2, m_dot_frac_RR, T_HTHPsource_out, W_air_LTsteamSink_in  = guess_values
        
        # print(f'guess_values: {[round(r, 5) for r in guess_values]}')
        
        "Steam cycle _________________________________________________________"
        self.SetRefrigerant(ref = 'water')
        f_heatloss_steam = self.inputs['f_heatloss_steam']
        T_low = self.inputs['T_low']
        T_high = self.inputs['T_W_TOP_degC']
        num_injections = self.inputs['num_injections']
        dT_inj = self.inputs['dT_inj']
        
        states_steam = {}
        
        "State point 1 / water"
        self.FluidProperties.update(CP.QT_INPUTS,1,T_low+273.15)
        p_low = self.FluidProperties.p()
        
        T1 = T_low
        p1 = p_low
        h1 = self.FluidProperties.hmass()
        s1 = self.FluidProperties.smass()
        V_dot1 = (m_dot1-m_dot_inj_total)/self.FluidProperties.rhomass()
        
        states_steam.update({'h1': h1,'T1': T1,'p1': p1})
        
        "Calculation of compressor characteristics"
        n_steam = 3700
        Ql_steam = m_dot_inj_total/965.3*1000*60
        eta_is_steam, eta_V_steam = [0.7, 0.8]
        
        "Multi-injection"
        self.FluidProperties.update(CP.QT_INPUTS,1,T_high+273.15)
        p_high = self.FluidProperties.p()
        
        # m_dot2 = (m_dot1-m_dot_inj_total) * m_dot_frac_high
        
        m_dot_frac_high = m_dot2/(m_dot1-m_dot_inj_total) 
        
        r = (p_high / p_low)**(1/num_injections)
        
        PR_steam = p_high/p_low
        PR_steam_perStage = r
        
        s_in = s1
        h_in = h1
        
        m_dot_inj_i = []
        W_dot_steam = 0
        m_dot3 = m_dot2
        dQ_dot_inj_i = []
        for i in range(num_injections):
            p_out = p_low*(r**(i+1))
            
            "Compression"
            self.FluidProperties.update(CP.PSmass_INPUTS,p_out,s_in)
            h_s2 = self.FluidProperties.hmass()
            
            h_w2 = (h_s2-h_in)/eta_is_steam + h_in
            h2 = h_w2 - f_heatloss_steam * (h_w2 - h_in)
            
            self.FluidProperties.update(CP.HmassP_INPUTS,h2,p_out)
            T2 = self.FluidProperties.T()-273.15
            
            states_steam.update({'h2.'+str(i+1):h2,'T2.'+str(i+1):T2,'p2.'+str(i+1):p_out})
            
            "Injection / water"
            self.FluidProperties.update(CP.PQ_INPUTS,p_out,1)
            T_out = self.FluidProperties.T()-273.15 + dT_inj
            
            self.FluidProperties.update(CP.PT_INPUTS,p_out,T_out+273.15)
            h3 = self.FluidProperties.hmass()
            s3 = self.FluidProperties.smass()
            
            T_inj = self.inputs['T_steam_SC']
            self.FluidProperties.update(CP.PT_INPUTS,p_high,T_inj+273.15)
            h3_inj = self.FluidProperties.hmass()
            
            m_dot_inj = (h2-h3) / (h3 - h3_inj) * m_dot3
            m_dot_inj_i.append(m_dot_inj)
            dQ_dot_inj_i.append(m_dot_inj*(h3 - h3_inj))
            
            W_dot_steam += m_dot3*(h2-h_in)
            
            m_dot3 += m_dot_inj
            
            s_in = s3 
            h_in = h3
            
            states_steam.update({'h3.'+str(i+1):h3,'T3.'+str(i+1):T_out,'p3.'+str(i+1):p_out})
        
        m_dot_inj_total_calc = sum(m_dot_inj_i)
        dQ_dot_inj = sum(dQ_dot_inj_i)
        p3 = p_out 
        
        "State point 4 - high / water"
        x4 = 1
        p4 = p3
        
        self.FluidProperties.update(CP.PQ_INPUTS,p4,x4)
        T4 = self.FluidProperties.T()-273.15         
        h4 = self.FluidProperties.hmass()
        
        states_steam.update({'h4':h4,'T4':T4,'p4':p4})
        
        "State point 5 / water"
        x5 = 0
        p5 = p4
        
        self.FluidProperties.update(CP.PQ_INPUTS,p5,x5)
        T5 = self.FluidProperties.T()-273.15         
        h5 = self.FluidProperties.hmass()
        
        states_steam.update({'h5':h5,'T5':T5,'p5':p5})
        
        "State point 6 / water"
        h6 = h5
        p6 = p1
        self.FluidProperties.update(CP.HmassP_INPUTS,h6,p1)
        T6 = self.FluidProperties.T()-273.15
        
        states_steam.update({'h6':h6,'T6':T6,'p6':p6})
        
        "State point 7 - low / water"
        m_dot7 = (m_dot1-m_dot_inj_total) * (1 - m_dot_frac_high)
        p7 = p1
        x7 = 1
        
        self.FluidProperties.update(CP.PQ_INPUTS,p7,x7)
        T7 = self.FluidProperties.T()-273.15         
        h7 = self.FluidProperties.hmass()
        
        states_steam.update({'h7':h7,'T7':T7,'p7':p7})
        
        "State point 7.5 / water"
        h75 = (m_dot3*h6 + m_dot7*h7)/m_dot1
        p75 = p1
        self.FluidProperties.update(CP.HmassP_INPUTS,h75,p75)
        T75 = self.FluidProperties.T()-273.15
        
        states_steam.update({'h7.5':h75,'T7.5':T75,'p7.5':p75})
        
        "State point 8 / water"
        p8 = p7
        x8 = 0
        self.FluidProperties.update(CP.PQ_INPUTS,p8,x8)
        T8 = self.FluidProperties.T()-273.15         
        h8 = self.FluidProperties.hmass()
        
        states_steam.update({'h8':h8,'T8':T8,'p8':p8})
        
        "State point 9 / water"
        m_dot9 = m_dot1
        p9 = p8
        T9 = self.inputs['T_steam_SC']
        if T9==T8:
            h9 = h8
        else:
            self.FluidProperties.update(CP.PT_INPUTS,p9,T9+273.15)
            h9 = self.FluidProperties.hmass()
        
        states_steam.update({'h9':h9,'T9':T9,'p9':p9})
        
        "State point 10 / water"
        m_dot10 = (m_dot1-m_dot_inj_total)
        T10 = self.inputs['T_steam_SC']
        p10 = p9
        self.FluidProperties.update(CP.PT_INPUTS,p10,T10+273.15)        
        h10 = self.FluidProperties.hmass()
        
        states_steam.update({'h10':h10,'T10':T10,'p10':p10})
        
        "State point 11 / water"
        m_dot11 = (m_dot1-m_dot_inj_total)
        p11 = p9
        self.FluidProperties.update(CP.PQ_INPUTS,p10,0)
        T11 = self.FluidProperties.T()-273.15         
        h11 = self.FluidProperties.hmass()
        states_steam.update({'h11':h11,'T11':T11,'p11':p11})
        
        Q_dot_steam_cond = m_dot3 * (h3 - h5) + m_dot9 * (h75 - h9)
        Q_dot_steam_cond_3_5 = m_dot3 * (h3 - h5)
        Q_dot_steam_cond_7_9 = m_dot9 * (h75 - h8) + m_dot9 * (h8 - h9)
        
        Q_dot_steam_evap = m_dot10 * (h1 - h10)
        W_dot_SRM_calc = Q_dot_steam_cond - Q_dot_steam_evap
        
        Q_dot_steam_sink = [m_dot3*(h3-h5)/1000 + m_dot9*(h75-h9)/1000, m_dot3*(h4-h5)/1000 + m_dot9*(h75-h9)/1000, m_dot9*(h75-h9)/1000, m_dot9*(h75-h9)/1000, m_dot9*(h8-h9)/1000, 0]
        
        "Low-temperature sink HX of steam cycle (LTsteamSink)_________________"
        
        self.SetRefrigerant(ref = 'water')
        # W_air_LTsteamSink_in = self.inputs['W_air_LTsteamSink_in']
        dT_pp_steamSink = self.inputs['dT_pp_steamSink']
        
        T_air_LTsteamSink_out = T_low - dT_pp_steamSink
        try:
            R_LTsteamSink_in = HAPropsSI('R','T',T_air_LTsteamSink_in+273.15,'P',101325,'W',W_air_LTsteamSink_in)
        except:
            R_LTsteamSink_in = "NA"
        h_Dair_LTsteamSink_in = HAPropsSI('H','T',T_air_LTsteamSink_in+273.15,'P',101325,'W',W_air_LTsteamSink_in)
        h_Dair_LTsteamSink_out = HAPropsSI('H','T',T_air_LTsteamSink_out+273.15,'P',101325,'W',W_air_LTsteamSink_in)
        R_Dair_LTsteamSink_out = HAPropsSI('R','T',T_air_LTsteamSink_out+273.15,'P',101325,'W',W_air_LTsteamSink_in)
        Q_dot_air_LTsteamSink = Q_dot_steam_cond_7_9
        m_dot_Dair_humDryer = Q_dot_air_LTsteamSink / (h_Dair_LTsteamSink_out - h_Dair_LTsteamSink_in)
        
        "High-temperature sink HX of steam cycle (HTsteamSink)________________"
        
        dT_pp_dryer = self.inputs['dT_pp_dryer']
        Wet_frac_RecMat_dryer_in = self.inputs['Wet_frac_RecMat_dryer_in']
        m_dot_RecMat_dryer = self.inputs['m_dot_RecMat_dryer']*1000/60/60
        cp_RecMat_dryer_dry = self.inputs['cp_RecMat_dryer_dry']*1000
        m_dot_RecMat_dryer_dry = m_dot_RecMat_dryer * (1-Wet_frac_RecMat_dryer_in)
        m_dot_dryer_water = m_dot_RecMat_dryer * Wet_frac_RecMat_dryer_in
        T_RecMat_dryer_out = self.inputs['T_RecMat_dryer_out']
        T_RecMat_dryer_in = self.inputs['T_RecMat_dryer_in']
        
        W_air_HTsteamSink_in = W_air_LTsteamSink_in
        h_Dair_HTsteamSink_in = h_Dair_LTsteamSink_out
        
        Q_dot_air_HTsteamSink = Q_dot_steam_cond_3_5
        
        m_dot_frac_dryer = self.inputs['m_dot_frac_dryer'] # 0.12 # min 0.7 max 0.12
        
        m_dot_Dair_dryDryer = m_dot_Dair_humDryer*m_dot_frac_dryer
        
        h_Dair_HTsteamSink_out = Q_dot_air_HTsteamSink/m_dot_Dair_dryDryer + h_Dair_HTsteamSink_in
        T_air_HTsteamSink_out = HAPropsSI('T','H',h_Dair_HTsteamSink_out,'P',101325,'W',W_air_HTsteamSink_in)-273.15
        
        
        "Dryer section with dry materials (dryDryer)__________________________" 
        W_air_humDryer_in = W_air_LTsteamSink_in
        
        def dryDryer(T_RecMat_dryer_in_guess):
            n_disc_HX =20
            
            dT = (T_RecMat_dryer_out-T_RecMat_dryer_in_guess)/n_disc_HX
            h_i = None
            T_i = None
            T_RecMat_i = None
            for i in range(n_disc_HX):
                if i ==0:
                    h_i0 = h_Dair_HTsteamSink_out
                    T_i0 = T_air_HTsteamSink_out
                    T_RecMat_i0 = T_RecMat_dryer_out
                    T_RecMat_i = T_RecMat_i0 - dT

                else:
                    h_i0 = h_i
                    T_i0 = T_i
                    T_RecMat_i0=T_RecMat_i
                    T_RecMat_i = T_RecMat_i0 - dT
                
                Q_dot_air = cp_RecMat_dryer_dry*m_dot_RecMat_dryer_dry*(T_RecMat_i0-T_RecMat_i)
                h_i = h_i0 - Q_dot_air/m_dot_Dair_dryDryer
                T_i = HAPropsSI('T','H',h_i,'P',101325,'W', W_air_humDryer_in)-273.15
            self.reference.update({'T_RecMat_humDryer_out': T_RecMat_i})
            self.reference.update({'T_air_dryDryer_in': T_i})
            self.reference.update({'h_Dair_dryDryer_out': h_i})
            
            h_Dair_dryDryer_out = h_i
            h_Dair_humDryer_in = (h_Dair_LTsteamSink_out*(1-m_dot_frac_dryer)*m_dot_Dair_humDryer+h_Dair_dryDryer_out*m_dot_Dair_dryDryer)/m_dot_Dair_humDryer
            T_air_humDryer_in = HAPropsSI('T','H',h_Dair_humDryer_in,'P',101325,'W', W_air_humDryer_in)-273.15
            self.reference.update({'h_Dair_humDryer_in': h_Dair_humDryer_in})
            self.reference.update({'T_air_humDryer_in': T_air_humDryer_in})
            
            return T_air_humDryer_in - dT_pp_dryer -T_RecMat_i
        
        T_air_out = fsolve(dryDryer, T_RecMat_dryer_out-1)[0]
        res_dryDryer = dryDryer(T_air_out)
        # print(f'Residual dryDryer: {res_dryDryer}')
        # print(f'T_air_out: {T_air_out}')
        T_RecMat_humDryer_out = self.reference['T_RecMat_humDryer_out']
        T_air_dryDryer_in = self.reference['T_air_dryDryer_in']
        h_Dair_dryDryer_out = self.reference['h_Dair_dryDryer_out']
        h_Dair_humDryer_in = self.reference['h_Dair_humDryer_in']
        T_air_humDryer_in = self.reference['T_air_humDryer_in']
        
        h_Dair_dryDryer_in = h_Dair_HTsteamSink_out
        m_dot_Dair_dryDryer = Q_dot_air_HTsteamSink/(h_Dair_HTsteamSink_out - h_Dair_HTsteamSink_in)
        
        m_dot_frac_dryer = m_dot_Dair_dryDryer/m_dot_Dair_humDryer
        

        Q_dot_air_dryDryer = m_dot_Dair_dryDryer*(h_Dair_dryDryer_in - h_Dair_dryDryer_out)
        # print(f'Q_dot_air_dryDryer: {Q_dot_air_dryDryer}, Q_dot_air_HTsteamSink: {Q_dot_air_HTsteamSink}')
        
        
        "Dryer section with humid materials (humDryer)________________________"
        
        T_RecMat_dryDryer_in = T_RecMat_humDryer_out
        
        W_air_humDryer_out = m_dot_dryer_water / m_dot_Dair_humDryer + W_air_humDryer_in
        
        h_Dair_humDryer_in = HAPropsSI('H','T',T_air_humDryer_in+273.15,'P',101325,'W', W_air_humDryer_in)
        
        def humDryer(T_air_out_guess):
            Twb_air_humDryer_in = HAPropsSI('Twb','T', T_air_humDryer_in+273.15,'P',101325,'W', W_air_humDryer_in)-273.15
            dHl_water_latent = CP.PropsSI('H', 'T', T_RecMat_humDryer_out +273.15, 'Q', 1, 'R718') - CP.PropsSI('H', 'T', T_RecMat_humDryer_out +273.15, 'Q', 0, 'R718')
            
            cp_water = CP.PropsSI('C', 'T', T_RecMat_humDryer_out +273.15, 'Q', 0, 'R718')
            cp_vapor = CP.PropsSI('C', 'T', T_air_out_guess +273.15, 'Q', 1, 'R718')
            cp_air = CP.PropsSI('C', 'T', T_air_out_guess +273.15, 'P', 101325, 'air')
            
            Q_dot_1 = m_dot_dryer_water*dHl_water_latent
            Q_dot_2 = m_dot_dryer_water*cp_vapor*(T_air_out_guess-Twb_air_humDryer_in)
            Q_dot_3 = m_dot_dryer_water*cp_water*(Twb_air_humDryer_in-T_RecMat_dryer_in)
            Q_dot_4 = m_dot_RecMat_dryer_dry*cp_RecMat_dryer_dry*(T_RecMat_humDryer_out-T_RecMat_dryer_in)
            
            Q_dot_humDryer = (Q_dot_1 + Q_dot_2 + Q_dot_3 + Q_dot_4)
        
            m_dot_Dair_humDryer_calc = Q_dot_humDryer/(cp_air*(T_air_humDryer_in-T_air_out_guess))
            self.outputs.update({'Q_dot_humDryer':Q_dot_humDryer})
            return m_dot_Dair_humDryer_calc - m_dot_Dair_humDryer
        
        T_air_humDryer_out = fsolve(humDryer, T_air_humDryer_in-1)[0]
        
        h_Dair_humDryer_out = HAPropsSI('H','T',T_air_humDryer_out+273.15,'P',101325,'W', W_air_humDryer_out)
        Q_dot_humDryer = self.outputs['Q_dot_humDryer'][0]
        
        try:
            W_air_humDryer_out_max = HAPropsSI('W','T',T_air_humDryer_out+273.15,'P',101325,'R', 1)
        except:
            return [1e10, 1e10, 1e10, 1e10, 1e10]
        
        if W_air_humDryer_out >= W_air_humDryer_out_max:
            W_air_humDryer_out = W_air_humDryer_out_max
        
        Q_dot_air_humDryer = Q_dot_humDryer
        Q_dot_air_dryer = Q_dot_air_humDryer + Q_dot_air_dryDryer 
        
        "Air Recirculation (AR) and Heat Recovery (AHR)_______________________"

        # m_dot_frac_RR = self.inputs['m_dot_frac_RR']
        
        m_dot_Dair_HTHPsource = m_dot_Dair_humDryer*(1 - m_dot_frac_RR) 
        m_dot_Dair_AR = m_dot_Dair_humDryer * m_dot_frac_RR 
        
        Tdp_Dair_dryer_out = HAPropsSI('Tdp','H',h_Dair_humDryer_out,'P',101325,'W',W_air_humDryer_out)-273.15
        
        # Heat recovery outlet in the cold side 
        W_air_HR_out = W_air_humDryer_out - m_dot_dryer_water/m_dot_Dair_HTHPsource
        h_air_HR_out = (m_dot_Dair_humDryer*h_Dair_LTsteamSink_in - m_dot_Dair_AR*h_Dair_humDryer_out)/m_dot_Dair_HTHPsource
        W_air_LTsteamSink_in_calc  = (W_air_humDryer_out*m_dot_Dair_AR + W_air_HR_out*m_dot_Dair_HTHPsource)/m_dot_Dair_humDryer
        
        R_cooling_ext_out = 1
        self.reference.update({'R_reference':R_cooling_ext_out})
        self.reference.update({'W_reference':W_air_HR_out})
        
        def humidity_difference(T_guess):
            try:
                W_calc = HAPropsSI('W', 'T', T_guess+273.15, 'P', 101325, 'R', self.reference['R_reference'])
                return W_calc - self.reference['W_reference']
            except:
                return 1e10
        
        T_initial_guess = T_air_LTsteamSink_in+1
        T_cooling_ext_out = fsolve(humidity_difference, T_initial_guess)[0]
        
        h_cooling_ext_out = HAPropsSI('H', 'T', T_cooling_ext_out+273.15, 'P', 101325, 'R', R_cooling_ext_out)
    
        T_air_HR_out = T_air_humDryer_out - self.inputs['epsilon_HR_HX']
        # T_air_HR_out = self.inputs['epsilon_HR_HX'] *(T_air_humDryer_out-T_cooling_ext_out)+T_cooling_ext_out
        
        h_air_HR_out_calc = HAPropsSI('H','T', T_air_HR_out+273.15,'P',101325,'W', W_air_HR_out)
    
        Q_dot_HX = m_dot_Dair_HTHPsource*(h_air_HR_out_calc - h_cooling_ext_out)
        
        T_air_HTHPsource_in = self.HX_AirCooling(m_dot_Dair=m_dot_Dair_HTHPsource,
                                           T_air_in=T_air_humDryer_out,
                                           Q_dot_HX_calc = Q_dot_HX,
                                           h_Dair_in=h_Dair_humDryer_out,
                                           W_air_in=W_air_humDryer_out,
                                           n_disc_HX = 20,
                                           )
        
        # print(f'T_air_HR_out: {T_air_HR_out}, T_cooling_ext_out: {T_cooling_ext_out}, T_air_humDryer_out: {T_air_humDryer_out}, T_air_HTHPsource_in: {T_air_HTHPsource_in}')
        
        h_HTHPsource_in = self.reference['h_i']
        W_air_HTHPsource_in = self.reference['W_i']
        W_air_HR_i = self.reference['W_i_array']
        
        R_air_HTHPsource_out = 1
        W_air_HTHPsource_out = HAPropsSI('W','T',T_HTHPsource_out+273.15,'P',101325,'R', R_air_HTHPsource_out)
        h_HTHPsource_out = HAPropsSI('H', 'T', T_HTHPsource_out+273.15, 'P', 101325, 'R', R_air_HTHPsource_out)
        
        "Cascade HTHP ________________________________________________________"
        
        h_HTHPsource_in=h_HTHPsource_in
        
        "Calculation of intermediate pressure"
        dT_pp_cond_HTHP = self.inputs['dT_pp_cond_HTHP']
        dT_pp_cascaHX_HTHP = self.inputs['dT_pp_cascaHX_HTHP']
        dT_pp_evap_HTHP = self.inputs['dT_pp_evap_HTHP']
        dT_pp_SHX = self.inputs['dT_pp_SHX']
        

        T_cond_HTHPtop = self.inputs['T_low'] + dT_pp_cond_HTHP
        T_evap_HTHPbot = T_HTHPsource_out - dT_pp_evap_HTHP - dT_pp_SHX
        
        ref_name_HTHPtop = 'R601a' # self.inputs['ref_name_HTHPtop']
        ref_name_HTHPbot = 'R600a' # self.inputs['ref_name_HTHPbot']
        
        self.SetRefrigerant(ref = ref_name_HTHPbot)
        self.FluidProperties.update(CP.QT_INPUTS,1,T_evap_HTHPbot+273.15)
        p_evap_HTHPbot = self.FluidProperties.p()
        
        self.SetRefrigerant(ref = ref_name_HTHPtop)
        self.FluidProperties.update(CP.QT_INPUTS,1,T_cond_HTHPtop+273.15)
        p_cond_HTHPtop = self.FluidProperties.p()
        
        T_HTHP_inter = None # self.inputs['T_HTHP_inter']
        if  T_HTHP_inter == None:
            T_evap_HTHPtop = math.sqrt((T_cond_HTHPtop+273.15)*(T_evap_HTHPbot+273.15))-273.15 # Geometric average
        else:
            T_evap_HTHPtop =  T_HTHP_inter
        
        self.FluidProperties.update(CP.QT_INPUTS,1,T_evap_HTHPtop+273.15)
        p_evap_HTHPtop = self.FluidProperties.p()
        
        T_cond_HTHPbot = T_evap_HTHPtop + dT_pp_cascaHX_HTHP
        
        self.SetRefrigerant(ref = ref_name_HTHPbot)
        self.FluidProperties.update(CP.QT_INPUTS,1,T_cond_HTHPbot+273.15)
        p_cond_HTHPbot = self.FluidProperties.p()
        
        PR_HTHP = p_cond_HTHPtop/p_evap_HTHPbot
    
        
        "Calculation of the top cycle"
        
        Q_dot_evap_HTHPtop, W_dot_HTHPtop, states_HTHPtop, PR_HTHPtop, Q_dot_sink_HTHPtop, Q_dot_source_HTHPtop, m_dot_HTHPtop = self.single_stage_HPmodel(ref_name = ref_name_HTHPtop, 
                                         T_cond = T_cond_HTHPtop, 
                                         T_evap = T_evap_HTHPtop,
                                         p_cond = p_cond_HTHPtop,
                                         p_evap = p_evap_HTHPtop,
                                         f_heatloss = self.inputs['f_heatloss_HTHPtop'], 
                                         eta_is = self.inputs['eta_is_HTHPtop'], 
                                         dT_superheat = self.inputs['dT_superheat_HTHPtop'], 
                                         epsilon_IHX = self.inputs['epsilon_IHX_HTHPtop'], 
                                         dT_sc = self.inputs['dT_sc_HTHPtop'], 
                                         Q_dot_sink_HTHP = Q_dot_steam_evap)

        "Calculation of the bottom cycle"
        
        Q_dot_evap_HTHPbot, W_dot_HTHPbot, states_HTHPbot, PR_HTHPbot, Q_dot_sink_HTHPbot, Q_dot_source_HTHPbot, m_dot_HTHPbot = self.single_stage_HPmodel(ref_name = ref_name_HTHPbot, 
                                         T_cond = T_cond_HTHPbot, 
                                         T_evap = T_evap_HTHPbot,
                                         p_cond = p_cond_HTHPbot,
                                         p_evap = p_evap_HTHPbot,
                                         f_heatloss = self.inputs['f_heatloss_HTHPbot'], 
                                         eta_is = self.inputs['eta_is_HTHPbot'], 
                                         dT_superheat = self.inputs['dT_superheat_HTHPbot'], 
                                         epsilon_IHX = self.inputs['epsilon_IHX_HTHPbot'], 
                                         dT_sc = self.inputs['dT_sc_HTHPbot'], 
                                         Q_dot_sink_HTHP = Q_dot_evap_HTHPtop)        
        
        "Source heat exchanger _______________________________________________"
        
        Q_dot_SHX_calc = Q_dot_evap_HTHPbot + self.inputs['Q_dot_source_ext']*1000
        
        
        
        self.SetRefrigerant(ref = 'water')
        self.FluidProperties.update(CP.PT_INPUTS, 101325, T_HTHPsource_out+273.15)
        h_water_HTHPsource_out = self.FluidProperties.hmass()
        
        Q_dot_SHX =m_dot_Dair_HTHPsource*((h_HTHPsource_in-h_HTHPsource_out) - (W_air_HTHPsource_in - W_air_HTHPsource_out)*h_water_HTHPsource_out)
        
        T_HTHPsource_out_calc = self.HX_AirCooling(m_dot_Dair = m_dot_Dair_HTHPsource,
                                           T_air_in = T_air_HTHPsource_in,
                                           Q_dot_HX_calc = Q_dot_SHX,
                                           h_Dair_in = h_HTHPsource_in,
                                           W_air_in = W_air_HTHPsource_in,
                                           n_disc_HX = 20,
                                           )
        
        # print(f'Q_dot_SHX diff: {(Q_dot_SHX-Q_dot_SHX_calc)}')
        # print(f'Q_dot_SHX: {(Q_dot_SHX)}, Q_dot_evap_HTHPbot: {(Q_dot_evap_HTHPbot)}')
        
        
        Q_dot_HPsource_air_i = self.reference['Q_dot_HX_array'][::-1]
        W_air_HPsource_out = self.reference['W_i']
        T_HPsource_air_i = self.reference['T_i_array']
        
        W_HPsource_air_i = self.reference['W_i_array']
        
        self.outputs.update({
                        'T_evap_HTHPbot':T_evap_HTHPbot,
                        'T_evap_HTHPtop':T_evap_HTHPtop,
                        'states_HTHPtop': states_HTHPtop,
                        'states_HTHPbot': states_HTHPbot,
                        'Q_dot_sink_HTHPtop': Q_dot_sink_HTHPtop,
                        'Q_dot_sink_HTHPbot': Q_dot_sink_HTHPbot,
                        'Q_dot_source_HTHPtop': Q_dot_source_HTHPtop,
                        'Q_dot_source_HTHPbot': Q_dot_source_HTHPbot,
                        'Q_dot_steamSource': Q_dot_steam_evap/1000,
                        'Q_dot_evap_HTHPtop':Q_dot_evap_HTHPtop,
                        'PR_HTHPtop': PR_HTHPtop,
                        'PR_HTHPbot': PR_HTHPbot,
                        'PR_HTHP': PR_HTHP,
                        'Q_dot_HPsource_air_i': Q_dot_HPsource_air_i,
                        'Q_dot_evap_HTHPbot':Q_dot_evap_HTHPbot/1000,
                        'W_dot_HTHPtop + W_dot_HTHPbot':W_dot_HTHPtop + W_dot_HTHPbot,
                        'm_dot_HTHPbot': m_dot_HTHPbot,
                        'm_dot_HTHPtop': m_dot_HTHPtop,
                        'Q_dot_SHX': Q_dot_HX,
                        'W_air_HPsource_out':W_air_HPsource_out,
                        'T_HTHPsource_out_i':T_HPsource_air_i,
                        'W_HPsource_air_i':W_HPsource_air_i
                        
                        })
        
        "External cooling ____________________________________________________"
        
        # print(f'W_air_HTHPsource_out - W_air_HR_out: {W_air_HTHPsource_out - W_air_HR_out}')
        
        # Calculate delta_W for physical feasibility check
        delta_W_cooling = W_air_HTHPsource_out - W_air_HR_out
        
        # Store for constraint checking
        self.outputs.update({'delta_W_cooling': delta_W_cooling})
        self.outputs.update({'W_air_HTHPsource_out': W_air_HTHPsource_out})
        
        if delta_W_cooling >= 0:
            # Physically feasible case
            self.FluidProperties.update(CP.PT_INPUTS, 101325, T_cooling_ext_out+273.15)
            h_water_cooling_ext_out = self.FluidProperties.hmass()
            self.FluidProperties.update(CP.PT_INPUTS, 101325, T_HTHPsource_out+273.15)
            h_water_HTHPsource_out = self.FluidProperties.hmass()
            
            m_dot_waterCond_cooling_ext = m_dot_Dair_HTHPsource * delta_W_cooling
            Q_dot_cooling_ext = m_dot_Dair_HTHPsource * (
                (h_HTHPsource_out - h_cooling_ext_out) - 
                delta_W_cooling * h_water_cooling_ext_out
            ) + m_dot_waterCond_cooling_ext * (h_water_HTHPsource_out - h_water_cooling_ext_out)
            Q_dot_water_cooling_ext = m_dot_waterCond_cooling_ext * (h_water_HTHPsource_out - h_water_cooling_ext_out)
        else:
            # Infeasible case - set to zero (constraint will handle this)
            Q_dot_cooling_ext = 0
            m_dot_waterCond_cooling_ext = 0
            Q_dot_water_cooling_ext = 0
            
        # print(f'Q_dot_cooling_ext: {Q_dot_cooling_ext}')
        "Evaporator of bottom HTHP ___________________________________________"
        
        Q_dot_source_ext = self.inputs['Q_dot_source_ext']*1000 
        m_dot_HPsource_water_out = m_dot_Dair_HTHPsource*(W_air_HTHPsource_in - self.outputs['W_air_HPsource_out'])
        
        T_source_out_HTHPbot = self.outputs['T_evap_HTHPbot'] + self.inputs['dT_pp_evap_HTHP']
        m_dot_source_HTHPbot = 20
        dT_source_HTHPbot = self.outputs['Q_dot_evap_HTHPbot']/(m_dot_source_HTHPbot*4.18)
        T_source_in_HTHPbot = T_source_out_HTHPbot + dT_source_HTHPbot
        
        "Condenser of bottom HTHP ____________________________________________"
        
        T_sink_in_HTHPbot = self.outputs['T_evap_HTHPtop'] + self.inputs['dT_pp_cascaHX_HTHP']/2
        m_dot_sink_HTHPbot = 70
        dT_sink_HTHPbot = self.outputs['Q_dot_evap_HTHPtop']/(m_dot_sink_HTHPbot*4.18*1000)
        T_sink_out_HTHPbot = T_sink_in_HTHPbot + dT_sink_HTHPbot
        
        "System calculations__________________________________________________"
        
        W_dot_tot = W_dot_steam + self.outputs['W_dot_HTHPtop + W_dot_HTHPbot']
        COP_HTHP = Q_dot_steam_evap/self.outputs['W_dot_HTHPtop + W_dot_HTHPbot']
        COP_steam = Q_dot_steam_cond/W_dot_steam
        COP_sys = Q_dot_steam_cond/(W_dot_tot)
        
        "Residual calculations _______________________________________________"
        
        # Normalize residuals for better solver performance
        res1 = abs(m_dot_inj_total - m_dot_inj_total_calc) / max(abs(m_dot_inj_total), 1e-6)
        energy_balance = abs(Q_dot_cooling_ext + Q_dot_SHX + Q_dot_air_dryer - Q_dot_air_LTsteamSink - Q_dot_air_HTsteamSink)
        res2 = energy_balance / max(abs(Q_dot_air_LTsteamSink+Q_dot_air_HTsteamSink), 1e-6)
        
        res7 = abs(W_air_LTsteamSink_in_calc - W_air_LTsteamSink_in) / max(abs(W_air_LTsteamSink_in_calc), 1e-6)
        res3 = abs(T_HTHPsource_out - T_HTHPsource_out_calc)/max(abs(T_HTHPsource_out_calc), 1e-6)
        
        res4 = abs(W_dot_steam - W_dot_SRM_calc) / max(abs(W_dot_steam), 1e-6)
        
        res5 = abs(delta_W_cooling) / max(abs(W_air_HR_out), 1e-6)
        
        res6 = abs(Q_dot_evap_HTHPbot - Q_dot_SHX)/max(abs(Q_dot_SHX), 1e-6)
        
        self.outputs.update({
                        'states_steam': states_steam,
                        'Q_dot_steam_sink': Q_dot_steam_sink,
                        'Q_dot_source_steam': [m_dot10*(h1-h10)/1000, m_dot10*(h11-h10)/1000, 0],
                        'm_dot_MVR_inlet': m_dot2,
                        'm_dot3': m_dot3,
                        'm_dot9': m_dot9,
                        'Q_dot_steamSource': Q_dot_steam_evap/1000,
                        'Tdp_Dair_dryer_out': Tdp_Dair_dryer_out,
                        'COP_HTHP': COP_HTHP,
                        'COP_steam': COP_steam,
                        'COP_sys': COP_sys,
                        'm_dot_dryer_water': m_dot_dryer_water,
                        'm_dot_Dair_humDryer': m_dot_Dair_humDryer,
                        'm_dot_Dair_dryDryer': m_dot_Dair_dryDryer,
                        'm_dot_HPsource_water_out': m_dot_HPsource_water_out,
                        'PR_steam': PR_steam,
                        'PR_steam_perStage': PR_steam_perStage,
                        'T_air_source': [T_air_humDryer_out, Tdp_Dair_dryer_out, T_HTHPsource_out],
                        'Q_dot_RecMat_Dryer_array': [(Q_dot_air_dryer)/1000, Q_dot_air_humDryer/1000, 0],
                        'T_RecMat_Dryer_array': [T_RecMat_dryer_out, T_RecMat_dryDryer_in, T_RecMat_dryer_in],
                        'Q_dot_air_Dryer_array': [Q_dot_air_dryer/1000, Q_dot_air_humDryer/1000, 0],
                        'T_air_Dryer_array': [T_air_HTsteamSink_out, T_air_humDryer_in, T_air_humDryer_out],
                        'Q_dot_air_steamSink_array': [(Q_dot_air_LTsteamSink+Q_dot_air_HTsteamSink)/1000, Q_dot_air_LTsteamSink/1000, 0],
                        'T_air_steamSink_array': [T_air_HTsteamSink_out, T_air_LTsteamSink_out, T_air_LTsteamSink_in],
                        'T_RecMat_Dryer_out': T_RecMat_dryer_out,
                        'Q_dot_steamSink': m_dot3*(h3-h5)/1000 + m_dot9*(h75-h9)/1000,
                        'Q_dot_dryer': (Q_dot_air_dryer)/1000,
                        'R_Dair_humDryer_in': R_Dair_LTsteamSink_out,
                        'W_air_humDryer_out': W_air_humDryer_out,
                        'W_air_humDryer_in': W_air_humDryer_in,
                        'W_air_humDryer_perDif': (W_air_humDryer_out-W_air_humDryer_in)/W_air_humDryer_in*100,
                        'X_dh_humDryer': h_Dair_humDryer_in - h_Dair_humDryer_out,
                        'Q_dot_humDryer': Q_dot_humDryer/1000,
                        'Q_dot_dryDryer': Q_dot_air_dryDryer/1000,
                        'T_air_Dryer_out': T_air_humDryer_out,
                        'T_air_Dryer_in_humidSection': T_air_humDryer_in,
                        'T_air_Dryer_in_drySection': T_air_HTsteamSink_out,
                        'W_dot_steam': W_dot_steam,
                        'm_dot_HTHP_sink': m_dot10,
                        'm_dot_source_HTHPbot': m_dot_source_HTHPbot,
                        'T_source_HTHPbot': [T_source_in_HTHPbot, T_source_out_HTHPbot],
                        'm_dot_sink_HTHPbot': m_dot_sink_HTHPbot,
                        'T_sink_HTHPbot': [T_sink_in_HTHPbot, T_sink_out_HTHPbot],
                        'Q_dot_cooling_ext': Q_dot_cooling_ext/1000,
                        'Wel_spec': W_dot_tot/1000/self.inputs['m_dot_RecMat_dryer'],
                        'W_array': {
                            'W_air_humDryer_out': round(W_air_humDryer_out, 6),
                            'W_air_HTHPsource_in': round(W_air_HTHPsource_in, 6),
                            'W_air_HTHPsource_out': round(W_air_HTHPsource_out, 6),
                            'W_air_HR_out': round(W_air_HR_out, 6),
                            'W_air_LTsteamSink_in': round(W_air_LTsteamSink_in, 6),
                            'delta_W_cooling': round(delta_W_cooling, 6)
                        },
                        'R_LTsteamSink_in': R_LTsteamSink_in,
                        'W_dot_tot': W_dot_tot/1000,
                        'W_air_HR_i': W_air_HR_i,
                        'm_dot_frac_RR': m_dot_frac_RR,
                        'm_dot_frac_high': m_dot_frac_high,
                        'T_HTHPsource_out': T_HTHPsource_out,
                        'T_air_HTHPsource_in': T_air_HTHPsource_in,
                        })
        
        residuals = [res1, 
                     res2, 
                     res3, 
                     res4, 
                     res5, 
                     res6,
                     res7]
        # print(f'Residuals: {[round(r, 12) for r in residuals]}')
        # print("_________________________________________________________")
        return residuals
    
    
    def calculate(self):
        """
        Main calculation method using constrained optimization (Solution 2).
        """
        from scipy.optimize import minimize, least_squares
        import numpy as np
        
        # Initial guess for inner optimization
        guess_root = [0.5, 0.003, 70, 0.04,0.001, 30, 0.03]
        
        # Bounds for inner optimization
        lb = [0.1, 0.0001, 20, 0.00001,0.00001, 0, 0.01]
        ub = [1.0, 0.1, 90, 0.99,0.5, 70, 0.1]
        
        bounds = list(zip(lb, ub))
        
        print("="*60)
        print("Starting Constrained Optimization (SLSQP)")
        print(f"Initial guess: {guess_root}")
        print(f"Bounds: {bounds}")
        print("Constraint: W_air_HTHPsource_out >= W_air_HR_out (delta_W >= 0)")
        print("="*60)
        
        # Store the last computed delta_W for constraint evaluation
        self._last_delta_W = None
        
        def m_dot_RR_opt(m_dot_frac_RR):
            self.inputs.update({'m_dot_frac_RR': m_dot_frac_RR[0]})
            
            result = least_squares(
                self.model, 
                guess_root, 
                bounds=(lb, ub),
                tr_solver='exact',
                jac='3-point',
                method='trf',
                ftol=1e-12,
                gtol=1e-12,
                xtol=1e-12,
                diff_step=1e-12
            )
            
            X = result.x
            final_residuals = self.model(X)
            
            # Store delta_W for constraint check
            self._last_delta_W = self.outputs.get('delta_W_cooling', -1e10)
            
            print(f'\nResults: {[round(x, 10) for x in X]}')
            print(f'\nFinal residuals: {[round(r, 10) for r in final_residuals]}')
            print(f'delta_W_cooling: {self._last_delta_W}')
            print("_________________________________________________________")
            
            return abs(self._last_delta_W)
        
        def water_balance_constraint(m_dot_frac_RR):
            """
            Constraint for the OUTER optimization over m_dot_frac_RR.
            Uses the delta_W computed by m_dot_RR_opt.
            """
            # Note: SLSQP evaluates constraints AFTER the objective,
            # so _last_delta_W should be populated
            if self._last_delta_W is None:
                # If not yet computed, run the objective to get it
                _ = m_dot_RR_opt(m_dot_frac_RR)
            
            return self._last_delta_W
        
        # Define constraint for outer optimization
        constraints = [
            {'type': 'ineq', 'fun': water_balance_constraint}
        ]
        
        try:
            # result = minimize(
            #     m_dot_RR_opt, 
            #     [0.1],  # Initial guess for m_dot_frac_RR
            #     method='SLSQP',
            #     constraints=constraints,
            #     bounds=[(0, 1)],
            # )
            # X = result.x
            
            "- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"

            result = least_squares(
                self.model, 
                guess_root, 
                bounds = (lb, ub),
                tr_solver ='exact',
                jac ='3-point',
                method ='trf',
                ftol = 1e-12,
                gtol = 1e-12,
                xtol = 1e-12,
                diff_step = 1e-12
            )
            
            X = result.x
            final_residuals = self.model(X)
            print(f'\nResults: {[round(x, 10) for x in X]}')
            print(f'\nFinal residuals: {[round(r, 10) for r in final_residuals]}')
            print(f'delta_W_cooling: {self.outputs["delta_W_cooling"]}')
            print("_________________________________________________________")
            "- - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -"
            self.outputs.update({'m_dot_frac_RR': X[0]})
            
        except ValueError as e:
            import traceback
            print(f"Error occurred: {e}")
            traceback.print_exc()
            return self.outputs
        
        # Final evaluation
        # final_residuals = self.model(X)
        
        # Check constraint satisfaction
        final_delta_W = self.outputs.get('delta_W_cooling', 0)
        constraint_satisfied = final_delta_W >= 0
        
        print(f'\n{"="*60}')
        print("FINAL SOLUTION")
        print(f'{"="*60}')
        # print(f'\nResults: {[round(x, 10) for x in X]}')
        # print(f'\nFinal residuals: {[round(r, 10) for r in final_residuals]}')
        # print(f'Sum of squared residuals: {sum(r**2 for r in final_residuals):.2e}')
        print(f'\nConstraint check:')
        print(f'  delta_W_cooling: {final_delta_W:.6f}')
        print(f'  Constraint satisfied: {constraint_satisfied}')
        print(f'{"="*60}')
        
        # Only proceed with post-processing if solution is reasonable

        try:
            self.plot_QT()
        except Exception as e:
            print(f"Warning: Could not generate plot: {e}")
        
        try:
            UA_values = self.calc_UA_values()
        except Exception as e:
            print(f"Warning: Could not calculate UA values: {e}")
            UA_values = {}
        
        try:
            self.LorenzEfficiency()
        except Exception as e:
            print(f"Warning: Could not calculate Lorenz efficiency: {e}")

        
        return [self.outputs, UA_values]

    
    def sensitivity_analysis(self):
        """
        Perform sensitivity analysis on W_air_LTsteamSink_in and create interactive plotly visualization.
        
        Analyzes the effect of:
        - W_air_LTsteamSink_in: [0.01, 0.02, 0.03]
        
        Creates two plots:
        1. Original plot with m_dot_frac_RR vs Wel_spec
        2. New plot with T_air_Dryer_in_drySection vs LorenzEff_HTHP_and_SteamHP, colored by T_air_HTHPsource_in
        """
        import numpy as np
        import plotly.graph_objects as go
        import plotly.express as px
        from plotly.subplots import make_subplots
        
        # Define parameter ranges
        W_air_LTsteamSink_in_values = [0.03]#,0.04]#[0.02, 0.022, 0.024, 0.026]
        m_dot_frac_dryer_values = [0.08, 0.085, 0.09, 0.095, 0.1]
        epsilon_HR_HX_values = [18,20,22]
        
        # Storage for results
        results = []
        
        print("Starting sensitivity analysis...")
        print(f"Total iterations: {len(W_air_LTsteamSink_in_values)}")
        
        # Progress counter
        iteration = 0
        total_iterations = len(W_air_LTsteamSink_in_values)*len(m_dot_frac_dryer_values)*len(epsilon_HR_HX_values)
        
        # Store original input value
        original_W_air = self.inputs.get('W_air_LTsteamSink_in', 0.01)
        original_m_dot_frac_dryer = self.inputs.get('m_dot_frac_dryer', 0.01)
        original_epsilon_HR_HX = self.inputs.get('epsilon_HR_HX', 0.01)
        
        # Run sensitivity analysis
        for epsilon_HR_HX in epsilon_HR_HX_values:
            for m_dot_frac_dryer in m_dot_frac_dryer_values:
                for W_air in W_air_LTsteamSink_in_values:
                    iteration += 1
                    print(f"\rProgress: {iteration}/{total_iterations} ({100*iteration/total_iterations:.1f}%) - W_air_LTsteamSink_in = {W_air}", end='')
                    
                    # Update inputs
                    self.inputs['W_air_LTsteamSink_in'] = W_air
                    self.inputs['m_dot_frac_dryer'] = m_dot_frac_dryer
                    self.inputs['epsilon_HR_HX'] = epsilon_HR_HX
                    
                    try:
                        # Run calculation
                        outputs, _ = self.calculate()
                        
                        # Get Lorenz efficiency - check if it exists in outputs
                        lorenz_eff = outputs.get('LorenzEff_HTHP_and_SteamHP', np.nan)
                        T_air_HTHPsource_in = outputs.get('T_air_HTHPsource_in', np.nan)
                        
                        # Store results with additional fields
                        results.append({
                            'W_air_LTsteamSink_in': W_air,
                            'm_dot_frac_RR': outputs['m_dot_frac_RR'],
                            'm_dot_frac_high': outputs['m_dot_frac_high'],
                            'Wel_spec': outputs['Wel_spec'],
                            'COP_sys': outputs['COP_sys'],
                            'COP_HTHP': outputs['COP_HTHP'],
                            'COP_steam': outputs['COP_steam'],
                            'Q_dot_evap_HTHPbot': outputs['Q_dot_evap_HTHPbot'],
                            'W_dot_tot': outputs['W_dot_tot'],
                            'T_air_Dryer_in_drySection': outputs['T_air_Dryer_in_drySection'],
                            'T_air_Dryer_out': outputs['T_air_Dryer_out'],
                            'T_air_Dryer_in_humidSection': outputs['T_air_Dryer_in_humidSection'],
                            'Q_dot_steamSink': outputs['Q_dot_steamSink'],
                            'Q_dot_dryer': outputs['Q_dot_dryer'],
                            'Q_dot_cooling_ext': outputs['Q_dot_cooling_ext'],
                            'T_evap_HTHPbot': outputs['T_evap_HTHPbot'],
                            'Tdp_Dair_dryer_out': outputs['Tdp_Dair_dryer_out'],
                            'W_air_humDryer_out': outputs['W_air_humDryer_out'],
                            # New fields for the second plot
                            'LorenzEff_HTHP_and_SteamHP': lorenz_eff,
                            'T_air_HTHPsource_in': T_air_HTHPsource_in,
                            'T_HTHPsource_out': outputs['T_HTHPsource_out'],
                            'm_dot_frac_dryer': m_dot_frac_dryer,
                            'epsilon_HR_HX': epsilon_HR_HX
                        })
                        
                        print(f" -> Wel_spec: {outputs['Wel_spec']:.2f} kWh/ton, "
                              f"m_dot_frac_RR: {outputs['m_dot_frac_RR']:.3f}, "
                              f"m_dot_frac_high: {outputs['m_dot_frac_high']:.3f}, "
                              f"T_air_Dryer_in: {outputs['T_air_Dryer_in_drySection']:.1f}°C, "
                              f"LorenzEff: {lorenz_eff:.3f if not np.isnan(lorenz_eff) else 'N/A'}")
                        
                    except Exception as e:
                        print(f"\nWarning: Calculation failed for W_air_LTsteamSink_in={W_air}")
                        print(f"Error: {str(e)}")
                        import traceback
                        traceback.print_exc()
                        # Store NaN for failed calculations
                        results.append({
                            'W_air_LTsteamSink_in': W_air,
                            'm_dot_frac_RR': np.nan,
                            'm_dot_frac_high': np.nan,
                            'Wel_spec': np.nan,
                            'COP_sys': np.nan,
                            'COP_HTHP': np.nan,
                            'COP_steam': np.nan,
                            'Q_dot_evap_HTHPbot': np.nan,
                            'W_dot_tot': np.nan,
                            'T_air_Dryer_in_drySection': np.nan,
                            'T_air_Dryer_out': np.nan,
                            'T_air_Dryer_in_humidSection': np.nan,
                            'Q_dot_steamSink': np.nan,
                            'Q_dot_dryer': np.nan,
                            'Q_dot_cooling_ext': np.nan,
                            'T_evap_HTHPbot': np.nan,
                            'Tdp_Dair_dryer_out': np.nan,
                            'W_air_humDryer_out': np.nan,
                            'LorenzEff_HTHP_and_SteamHP': np.nan,
                            'T_air_HTHPsource_in': np.nan,
                            'T_HTHPsource_out': np.nan,
                            'm_dot_frac_dryer': m_dot_frac_dryer,
                            'epsilon_HR_HX': epsilon_HR_HX
                        })
        
        # Restore original input value
        self.inputs['W_air_LTsteamSink_in'] = original_W_air
        self.inputs['m_dot_frac_dryer'] = original_m_dot_frac_dryer
        self.inputs['epsilon_HR_HX'] = original_epsilon_HR_HX
        
        print("\n\nCreating visualization...")
        
        # Filter valid results
        valid_results = [r for r in results if not np.isnan(r['T_air_Dryer_in_drySection'])]
        
        if not valid_results:
            print("Error: No valid results to plot!")
            return results, None
        
        # ==================== PLOT 1: Original Plot ====================
        # Get temperature range for color normalization
        T_min = min([r['T_air_Dryer_in_drySection'] for r in valid_results])
        T_max = max([r['T_air_Dryer_in_drySection'] for r in valid_results])
        
        print(f"Temperature range (T_air_Dryer_in_drySection): {T_min:.1f} - {T_max:.1f} °C")
        
        # Get m_dot_frac_high range for symbol mapping
        m_dot_high_values = sorted(list(set([r['m_dot_frac_high'] for r in valid_results if not np.isnan(r['m_dot_frac_high'])])))
        
        # Create symbol mapping based on m_dot_frac_high ranges
        def get_symbol_for_m_dot_high(value):
            if value < 0.1:
                return 'circle'
            elif value < 0.2:
                return 'square'
            elif value < 0.3:
                return 'diamond'
            elif value < 0.4:
                return 'triangle-up'
            else:
                return 'star'
        
        def get_symbol_name(value):
            if value < 0.1:
                return '○ (<0.1)'
            elif value < 0.2:
                return '□ (0.1-0.2)'
            elif value < 0.3:
                return '◇ (0.2-0.3)'
            elif value < 0.4:
                return '△ (0.3-0.4)'
            else:
                return '☆ (≥0.4)'
        
        # Create colormap for temperature (blue to yellow - Viridis)
        colorscale = px.colors.sequential.Viridis
        
        # Function to get color from temperature value
        def get_color(temp_val, t_min, t_max):
            if np.isnan(temp_val) or t_max == t_min:
                return colorscale[len(colorscale)//2]
            norm_val = (temp_val - t_min) / (t_max - t_min)
            norm_val = max(0, min(1, norm_val))  # Clamp to [0, 1]
            idx = int(norm_val * (len(colorscale) - 1))
            return colorscale[idx]
        
        # Create plotly figure for Plot 1
        fig1 = go.Figure()
        
        # Add traces for each W_air_LTsteamSink_in value
        for W_air in W_air_LTsteamSink_in_values:
            # Filter results for this W_air value
            filtered_results = [r for r in valid_results if r['W_air_LTsteamSink_in'] == W_air]
            
            if not filtered_results:
                continue
            
            for result in filtered_results:
                x_data = [result['m_dot_frac_RR']]
                y_data = [result['Wel_spec']]
                t_data = result['T_air_Dryer_in_drySection']
                m_dot_high = result['m_dot_frac_high']
                
                color = get_color(t_data, T_min, T_max)
                symbol = get_symbol_for_m_dot_high(m_dot_high)
                
                # Create hover text with detailed information
                hover_text = (
                    f"<b>W_air_LTsteamSink_in: {result['W_air_LTsteamSink_in']:.3f} kg/kg</b><br>"
                    f"<br><b>Outputs:</b><br>"
                    f"m_dot_frac_RR: {result['m_dot_frac_RR']:.4f}<br>"
                    f"m_dot_frac_high: {result['m_dot_frac_high']:.4f}<br>"
                    f"Wel_spec: {result['Wel_spec']:.2f} kWh/ton<br>"
                    f"T_air_Dryer_in (dry): {result['T_air_Dryer_in_drySection']:.1f} °C<br>"
                    f"T_air_Dryer_out: {result['T_air_Dryer_out']:.1f} °C<br>"
                    f"T_air_Dryer_in (humid): {result['T_air_Dryer_in_humidSection']:.1f} °C<br>"
                    f"<br><b>Performance:</b><br>"
                    f"COP_sys: {result['COP_sys']:.2f}<br>"
                    f"COP_HTHP: {result['COP_HTHP']:.2f}<br>"
                    f"COP_steam: {result['COP_steam']:.2f}<br>"
                    f"W_tot: {result['W_dot_tot']:.1f} kW<br>"
                    f"<br><b>Heat flows:</b><br>"
                    f"Q_dot_dryer: {result['Q_dot_dryer']:.1f} kW<br>"
                    f"Q_dot_steamSink: {result['Q_dot_steamSink']:.1f} kW<br>"
                    f"Q_dot_cooling_ext: {result['Q_dot_cooling_ext']:.1f} kW<br>"
                    f"Q_dot_evap_HTHPbot: {result['Q_dot_evap_HTHPbot']:.1f} kW<br>"
                    f"<br><b>Temperatures:</b><br>"
                    f"T_evap_HTHPbot: {result['T_evap_HTHPbot']:.1f} °C<br>"
                    f"Tdp_Dair_dryer_out: {result['Tdp_Dair_dryer_out']:.1f} °C"
                )
                
                # Add trace
                fig1.add_trace(go.Scatter(
                    x=x_data,
                    y=y_data,
                    mode='markers',
                    name=f'W_air={W_air:.2f}, m_high={m_dot_high:.3f}',
                    marker=dict(
                        symbol=symbol,
                        size=18,
                        color=color,
                        line=dict(width=2, color='white')
                    ),
                    hovertext=[hover_text],
                    hoverinfo='text',
                    showlegend=False,
                ))
        
        # Add annotations for each point showing the W_air value
        for result in valid_results:
            fig1.add_annotation(
                x=result['m_dot_frac_RR'],
                y=result['Wel_spec'],
                text=f"W={result['W_air_LTsteamSink_in']:.3f}",
                showarrow=True,
                arrowhead=2,
                arrowsize=1,
                arrowwidth=1,
                arrowcolor='gray',
                ax=30,
                ay=-30,
                font=dict(size=10, color='black'),
                bgcolor='white',
                bordercolor='gray',
                borderwidth=1
            )
        
        # Update layout for Plot 1
        fig1.update_layout(
            xaxis=dict(
                title='Air Recirculation Fraction (m_dot_frac_RR) [-]',
                gridcolor='lightgray',
                showgrid=True,
                zeroline=True,
            ),
            yaxis=dict(
                title='Specific Electricity Consumption (Wel_spec) [kWh/ton]',
                gridcolor='lightgray',
                showgrid=True,
                zeroline=True
            ),
            plot_bgcolor='white',
            hovermode='closest',
            width=1200,
            height=800,
            font=dict(size=12),
        )
        
        # Add symbol legend as annotation for Plot 1
        symbol_legend_text = (
            "<b>m_dot_frac_high symbols:</b><br>"
            "○ Circle: < 0.1<br>"
            "□ Square: 0.1 - 0.2<br>"
            "◇ Diamond: 0.2 - 0.3<br>"
            "△ Triangle: 0.3 - 0.4<br>"
            "☆ Star: ≥ 0.4"
        )
        
        fig1.add_annotation(
            xref="paper", yref="paper",
            x=0.98, y=0.02,
            text=symbol_legend_text,
            showarrow=False,
            font=dict(size=10),
            align="left",
            bgcolor="white",
            bordercolor="black",
            borderwidth=1,
            borderpad=5
        )
        
        # Add colorbar for temperature in Plot 1
        all_temps = [r['T_air_Dryer_in_drySection'] for r in valid_results]
        
        fig1.add_trace(go.Scatter(
            x=[None] * len(all_temps),
            y=[None] * len(all_temps),
            mode='markers',
            marker=dict(
                colorscale='Viridis',
                cmin=T_min,
                cmax=T_max,
                color=all_temps,
                colorbar=dict(
                    title="T_air_Dryer_in<br>(dry section)<br>[°C]",
                    thickness=20,
                    len=0.7,
                    x=1.12,
                    y=0.5,
                    tickformat='.1f'
                ),
                showscale=True
            ),
            showlegend=False,
            hoverinfo='skip'
        ))
        
        # Save figure 1
        fig1.write_html('sensitivity_analysis_W_air_LTsteamSink.html')
        print("Plot 1 saved as 'sensitivity_analysis_W_air_LTsteamSink.html'")
        
        # ==================== PLOT 2: Lorenz Efficiency Plot ====================
        
        # Filter results with valid Lorenz efficiency
        valid_lorenz_results = [r for r in valid_results if not np.isnan(r.get('LorenzEff_HTHP_and_SteamHP', np.nan))]
        
        if not valid_lorenz_results:
            print("Warning: No valid Lorenz efficiency results to plot!")
            # Show only the first figure
            fig1.show()
            return results, fig1
        
        # Get T_air_HTHPsource_in range for colorbar
        T_source_in_values = [r['T_air_HTHPsource_in'] for r in valid_lorenz_results if not np.isnan(r['T_air_HTHPsource_in'])]
        
        if not T_source_in_values:
            print("Warning: No valid T_air_HTHPsource_in values!")
            fig1.show()
            return results, fig1
        
        T_source_in_min = min(T_source_in_values)
        T_source_in_max = max(T_source_in_values)
        
        print(f"T_air_HTHPsource_in range: {T_source_in_min:.1f} - {T_source_in_max:.1f} °C")
        
        # Create plotly figure for Plot 2
        fig2 = go.Figure()
        
        # Prepare data for the scatter plot
        x_data_lorenz = []
        y_data_lorenz = []
        color_data_lorenz = []
        hover_texts_lorenz = []
        
        for result in valid_lorenz_results:
            x_val = result['T_air_Dryer_in_drySection']
            y_val = result['LorenzEff_HTHP_and_SteamHP']
            color_val = result['T_air_HTHPsource_in']
            
            if not np.isnan(x_val) and not np.isnan(y_val) and not np.isnan(color_val):
                x_data_lorenz.append(x_val)
                y_data_lorenz.append(y_val)
                color_data_lorenz.append(color_val)
                
                # Create hover text
                hover_text = (
                    f"<b>Operating Point</b><br>"
                    f"<br><b>Plot Variables:</b><br>"
                    f"T_air_Dryer_in (dry): {result['T_air_Dryer_in_drySection']:.1f} °C<br>"
                    f"LorenzEff_HTHP_and_SteamHP: {result['LorenzEff_HTHP_and_SteamHP']:.4f}<br>"
                    f"T_air_HTHPsource_in: {result['T_air_HTHPsource_in']:.1f} °C<br>"
                    f"<br><b>Additional Temperatures:</b><br>"
                    f"T_HTHPsource_out: {result['T_HTHPsource_out']:.1f} °C<br>"
                    f"T_air_Dryer_in (humid): {result['T_air_Dryer_in_humidSection']:.1f} °C<br>"
                    f"T_air_Dryer_out: {result['T_air_Dryer_out']:.1f} °C<br>"
                    f"<br><b>Input Parameters:</b><br>"
                    f"W_air_LTsteamSink_in: {result['W_air_LTsteamSink_in']:.4f} kg/kg<br>"
                    f"m_dot_frac_dryer: {result['m_dot_frac_dryer']:.4f}<br>"
                    f"epsilon_HR_HX: {result['epsilon_HR_HX']:.1f}<br>"
                    f"<br><b>Performance:</b><br>"
                    f"COP_sys: {result['COP_sys']:.2f}<br>"
                    f"Wel_spec: {result['Wel_spec']:.2f} kWh/ton"
                )
                hover_texts_lorenz.append(hover_text)
        
        # Add scatter trace with colorbar
        fig2.add_trace(go.Scatter(
            x=x_data_lorenz,
            y=y_data_lorenz,
            mode='markers',
            marker=dict(
                size=16,
                color=color_data_lorenz,
                colorscale='Plasma',  # Different colorscale for distinction
                cmin=T_source_in_min,
                cmax=T_source_in_max,
                colorbar=dict(
                    title="T_air_HTHPsource_in<br>[°C]",
                    thickness=20,
                    len=0.7,
                    x=1.02,
                    y=0.5,
                    tickformat='.1f'
                ),
                showscale=True,
                line=dict(width=2, color='white')
            ),
            hovertext=hover_texts_lorenz,
            hoverinfo='text',
            showlegend=False,
        ))
        
        # Add annotations with m_dot_frac_dryer values
        for i, result in enumerate(valid_lorenz_results):
            if not np.isnan(result['T_air_Dryer_in_drySection']) and not np.isnan(result['LorenzEff_HTHP_and_SteamHP']):
                fig2.add_annotation(
                    x=result['T_air_Dryer_in_drySection'],
                    y=result['LorenzEff_HTHP_and_SteamHP'],
                    text=f"m_dryer={result['m_dot_frac_dryer']:.3f}",
                    showarrow=True,
                    arrowhead=2,
                    arrowsize=1,
                    arrowwidth=1,
                    arrowcolor='gray',
                    ax=40,
                    ay=-25,
                    font=dict(size=9, color='black'),
                    bgcolor='white',
                    bordercolor='gray',
                    borderwidth=1
                )
        
        # Update layout for Plot 2
        fig2.update_layout(
            title={
                'text': 'Lorenz Efficiency Analysis<br>' +
                        '<sub>X: T_air_Dryer_in (dry section) | Y: Lorenz Efficiency | Color: T_air_HTHPsource_in</sub>',
                'x': 0.5,
                'xanchor': 'center',
                'font': dict(size=16)
            },
            xaxis=dict(
                title='T_air_Dryer_in (dry section) [°C]',
                gridcolor='lightgray',
                showgrid=True,
                zeroline=True,
            ),
            yaxis=dict(
                title='Lorenz Efficiency (HTHP + Steam HP) [-]',
                gridcolor='lightgray',
                showgrid=True,
                zeroline=True,
                tickformat='.3f'
            ),
            plot_bgcolor='white',
            hovermode='closest',
            width=1200,
            height=800,
            font=dict(size=12),
        )
        
        # Save figure 2
        fig2.write_html('sensitivity_analysis_lorenz_efficiency.html')
        print("Plot 2 saved as 'sensitivity_analysis_lorenz_efficiency.html'")
        
        # Show both figures
        fig1.show()
        fig2.show()
        
        # ==================== SUMMARY TABLE ====================
        print("\n" + "="*140)
        print("SENSITIVITY ANALYSIS SUMMARY - EXTENDED TABLE")
        print("="*140)
        
        if valid_results:
            print(f"\nNumber of valid results: {len(valid_results)}")
            
            # Extended results table header
            header = "{:<12} {:<12} {:<10} {:<18} {:<18} {:<15} {:<18} {:<15}".format(
                "m_frac_RR", "m_frac_high", "Wel_spec", "LorenzEff_HTHP_St", 
                "T_Dryer_in_dry", "T_HTHPsrc_in", "T_HTHPsrc_out", "T_Dryer_in_hum")
            
            print("\n" + header)
            print("-" * 140)
            
            for r in valid_results:
                # Handle potential NaN values gracefully
                lorenz_eff = r.get('LorenzEff_HTHP_and_SteamHP', np.nan)
                T_HTHPsource_in = r.get('T_air_HTHPsource_in', np.nan)
                T_HTHPsource_out = r.get('T_HTHPsource_out', np.nan)
                
                lorenz_str = f"{lorenz_eff:.4f}" if not np.isnan(lorenz_eff) else "N/A"
                T_src_in_str = f"{T_HTHPsource_in:.1f}" if not np.isnan(T_HTHPsource_in) else "N/A"
                T_src_out_str = f"{T_HTHPsource_out:.1f}" if not np.isnan(T_HTHPsource_out) else "N/A"
                
                row = "{:<12.4f} {:<12.4f} {:<10.2f} {:<18} {:<18.1f} {:<15} {:<18} {:<15.1f}".format(
                    r['m_dot_frac_RR'],
                    r['m_dot_frac_high'],
                    r['Wel_spec'],
                    lorenz_str,
                    r['T_air_Dryer_in_drySection'],
                    T_src_in_str,
                    T_src_out_str,
                    r['T_air_Dryer_in_humidSection'])
                print(row)
            
            # Additional table with T_air_Dryer_out
            print("\n" + "-"*100)
            print("ADDITIONAL TEMPERATURE DATA")
            print("-"*100)
            
            header2 = "{:<12} {:<18} {:<18} {:<15} {:<10}".format(
                "m_frac_dryer", "T_Dryer_in_dry", "T_Dryer_in_humid", "T_Dryer_out", "COP_sys")
            print(header2)
            print("-"*100)
            
            for r in valid_results:
                row2 = "{:<12.4f} {:<18.1f} {:<18.1f} {:<15.1f} {:<10.2f}".format(
                    r.get('m_dot_frac_dryer', np.nan),
                    r['T_air_Dryer_in_drySection'],
                    r['T_air_Dryer_in_humidSection'],
                    r['T_air_Dryer_out'],
                    r['COP_sys'])
                print(row2)
            
        print("="*140)
        
        return results, (fig1, fig2)


if __name__ == "__main__":
    inputs = {
        'HLF_W_CP_-' : 0.05, #f_heatloss_steam, -
        'IE_W_CP_-' : 0.7, # eta_is_steam, -     
        'T_W_BOT_degC': 130, #T_low, C
        'T_W_TOP_degC': 200, # T_high, C
        'T_W_SC_degC' : 80, # T_steam_SC, C
        
        'HLF_HC_TOP_CP_-': 0.05, # f_heatloss_HTHPtop, -  
        'HLF_HC_BOT_CP_-' : 0.05, # 'f_heatloss_HTHPbot', -
        'IE_HC_TOP_CP_-': 0.7, # eta_is_HTHPtop, -
        'IE_HC_BOT_CP_-': 0.7, # eta_is_HTHPbot, -
        'DT_PP_CD_K': 5, # dT_pp_cond_HTHP, K
        'DT_PP_IC_K': 10, # dT_pp_cascaHX_HTHP, K
        'DT_PP_EVP_K': 3, # dT_pp_evap_HTHP, K
        'DT_PP_SRC_K': 10, # dT_pp_SHX, K
        'DT_PP_DRY_K':15, # dT_pp_dryer, K
        'DT_HC_TOP_SGHX_K': 3, # dT_superheat_HTHPtop, K
        'DT_HC_BOT_SGHX_K': 3, # dT_superheat_HTHPbot, K
        'EHX_HC_TOP_IC_-': 0.8, # epsilon_IHX_HTHPtop, -
        'EHX_HC_BOT_IC_-': 0.8, # epsilon_IHX_HTHPbot, -
        'DT_HC_TOP_SC_K': 1e-3, # dT_sc_HTHPtop, K
        'DT_HC_BOT_SC_K': 1e-3, # dT_sc_HTHPbot, K
        
        'MC_RAP_IN_DRY_-': 0.05, # Wet_frac_RecMat_dryer_in, -
        'T_RAP_IN_DRY_degC': 10, # T_RecMat_dryer_in, C
        'T_RAP_OUT_DRY_degC': 150, # T_RecMat_dryer_out, C
        'MF_RAP_IN_DRY_TonPh': 10,# m_dot_RecMat_dryer, T/hr 
        'CHP_RAP_IN_DRY_kJPkgK': 0.8, # cp_RecMat_dryer_dry, kJ/kgK
        'DT_W_PP_CD_K': 10, # dT_pp_steamSink, K
        'Q_IN_ESRC_kW': 0, # Q_dot_source_ext, kW
        # Non standardized inputs

        'epsilon_HR_HX':15,
        'W_air_LTsteamSink_in':0.03,
        'm_dot_frac_dryer':0.08
              }

    systemmodel = SystemModel(inputs = inputs)
        
    
    outputs, UA_values = systemmodel.calculate()
    
    " Run sensitivity analysis"
    # results, fig = systemmodel.sensitivity_analysis()
    
    

# print(HAPropsSI('H','T',98+273.15,'P',101325,'R', 1))
# print(HAPropsSI('W','H',23076302.77378646*1.3,'P',101325,'R', 1))
