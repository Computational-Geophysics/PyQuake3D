import numpy as np
import struct
import matplotlib.pyplot as plt
from math import *
import pyquake3d.SH_greenfunction as SH_greenfunction
import pyquake3d.DH_greenfunction as DH_greenfunction
import os
import sys
#import json
from concurrent.futures import ProcessPoolExecutor
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.interpolate import griddata
import pyquake3d.readmsh as readmsh
#import cupy as cp
from collections import deque
from scipy.ndimage import gaussian_filter1d
import pyquake3d.Hmatrix as Hmat
import joblib
import pyquake3d.config as config
from pyquake3d.config import comm, rank, size
from mpi4py import MPI
import pyvista as pv
from scipy.linalg import lu_factor, lu_solve
import logging
from datetime import datetime
import vtk
import gc  # Garbage collection
import psutil


RK_VELOCITY_ATOL = 1e-14  # m/s
RK_VELOCITY_RTOL = 1e-4


def find_boundary_edges_and_nodes(triangles,node_exclude=[]):
    from collections import defaultdict
    edge_count = defaultdict(int)
    boundary_nodes = set()

    # Iterate over each triangle and count the occurrences of edges
    for tri in triangles:
        edges = [
            tuple(sorted([tri[0], tri[1]])),
            tuple(sorted([tri[1], tri[2]])),
            tuple(sorted([tri[2], tri[0]])),
        ]
        for edge in edges:
            edge_count[edge] += 1

    # Find edges that appear only once and record the nodes on those edges
    boundary_edges = []
    for edge, count in edge_count.items():
        if count == 1:
            boundary_edges.append(edge)
            boundary_nodes.update(edge)


    boundary_nodes=np.array(list(boundary_nodes))
    # print(boundary_nodes, node_exclude)
    boundary_nodes = boundary_nodes[~np.isin(boundary_nodes, node_exclude)]



    return boundary_edges, boundary_nodes


def get_sumS(X,Y,Z,nodelst,elelst):
    Ts,Ss,Ds=0,0,1
    mu=0.33e11
    lambda_=0.33e11
    Strs=[]
    Stra=[]
    Dis=[]
    for i in range(len(elelst)):
        P1=np.copy(nodelst[elelst[i,0]-1])
        P2=np.copy(nodelst[elelst[i,1]-1])
        P3=np.copy(nodelst[elelst[i,2]-1])
        Stress,Strain=SH_greenfunction.TDstressHS(X,Y,Z,P1,P2,P3,Ss,Ds,Ts,mu,lambda_)

        P1=np.copy(nodelst[elelst[i,0]-1])
        P2=np.copy(nodelst[elelst[i,1]-1])
        P3=np.copy(nodelst[elelst[i,2]-1])
        ue,un,uv=DH_greenfunction.TDdispHS(X,Y,Z,P1,P2,P3,Ss,Ds,Ts,0.25)
        
        Dis_tems=np.array([ue,un,uv])
        #print(ue.shape,un.shape)
        if(len(Strs)==0):
            Strs=Stress
            Stra=Strain
            Dis=Dis_tems
        else:
            Strs=Strs+Stress
            Stra=Stra+Strain
            Dis=Dis+Dis_tems
    return Dis,Strs,Stra


from scipy.spatial.distance import cdist

# Calculate the distance between two node coord
def find_min_euclidean_distance(coords1, coords2):
    # Use scipy.spatial.distance.cdist to compute pairwise distances
    distances = cdist(coords1, coords2, 'euclidean')
    # Find the minimum distance and its corresponding indices
    min_idx = np.unravel_index(np.argmin(distances), distances.shape)
    min_distance = distances[min_idx]
    return min_distance


# Read parameters
def readPara0(fname):
    Para0={}
    f=open(fname,'r')
    for line in f:
        #print(line)
        if ':' in line:
            tem=line.split(':')
            #if(tem[0]==)
            Para0[tem[0].strip()]=tem[1].strip()
    return Para0

def clac_revn_vchange_filter(v):
    sigma = 2
    smoothed_y = gaussian_filter1d(v, sigma=sigma)
    revn=[]
    vchange=[]
    for i in range(len(v)):
        vchange.append(abs((v[i]-smoothed_y[i])/smoothed_y[i]))
    #plt.plot(v)
    #plt.plot(smoothed_y)
    #vchange=np.array(vchange)*(1.0-exp(-10000*np.mean(v)))
    if(np.mean(v)>0.001):
        vchange=np.array(vchange)*0.0
    #plt.show()
    return np.mean(vchange)


def outgeomesh(fanme,node,ele):
    Nn=len(node)
    Ne=len(ele)
    fname1=fanme.split('.')[0]
    f=open(fname1+'.msh','w')
    f.write('$MeshFormat\n')
    f.write('2.2 0 8\n')
    f.write('$EndMeshFormat\n')
    f.write('$Nodes\n')
    f.write('%d\n'%Nn)
    for i in range(Nn):
        f.write('%d %f %f %f\n'%(i+1,node[i,0],node[i,1],node[i,2]))
    f.write('$EndNodes\n')
    f.write('$Elements\n')
    f.write('%d\n'%Ne)
    for i in range(Ne):
        f.write('%d 2 2 0 1 %d %d %d\n'%(i+1,ele[i,0],ele[i,1],ele[i,2]))
    f.write('$EndElements\n')


class QDsim:
    def __init__(self,elelst,nodelst,Para):
        #for i in range(len(xg)):
        
        fnamePara=Para['parameter directory']
        last_backslash_index = fnamePara.rfind('/')
        self.compute_time = 0.0
        self.comm_time = 0.0
        self.RK_time=0.0
        self.mpi_velocity_reduce_time = 0.0
        self.mpi_mvm_compute_time = 0.0
        self.mpi_rate_reduce_time = 0.0
        self.mpi_mvm_calls = 0
        self.indexTnnegtive=[]
        # get Parameter file name
        if last_backslash_index != -1:
            self.dirname = fnamePara[:last_backslash_index]
        else:
            self.dirname = fnamePara
        #print(self.dirname)
        self.Para0=Para
        #parameter define
        self.Corefunc_directory=self.Para0['Corefunc directory']
        self.save_corefunc=self.Para0['save Corefunc']
        jud_ele_order=self.Para0['Node_order']
        jud_scalekm=self.Para0['Scale_km']
        self.mu=self.Para0['Shear modulus']
        self.lambda_=self.Para0['Lame constants']
        self.density=self.Para0['Rock density']
        self.halfspace_jud=self.Para0['Half space']
        self.InputHetoparamter=self.Para0['InputHetoparamter']
        self.hmatrix_mpi_plot=self.Para0['Hmatrix_mpi_plot']
        self.Ifdila=False
        self.Ifthermal=False
        self.Regularized_fault_zone=0
        self.InputRFZ=False
        #self.halfwidth=self.Para0['Half width']

        self.mpioutdirectory='Outputfiles'
        if not os.path.exists(self.mpioutdirectory):
            os.mkdir(self.mpioutdirectory)


        try:
            self.Regularized_fault_zone=self.Para0['Regularized fault zone']
            self.InputRFZ=self.Para0['InputRFZ']
            self.InputRFZ_file=self.Para0['InputRFZ file']
            self.regeps = np.loadtxt(self.dirname + "/eps.txt")

        except:
            pass

        try:
            
            self.Ifdila=self.Para0['If Dilatancy']
            self.Ifcouple=self.Para0['If Coupledthermal']
            self.DilatancyC=self.Para0['Dilatancy coefficient']
            self.Chyd=self.Para0['Hydraulic diffusivity']
            #self.hw=float(self.Para0['Low permeability zone thickness'])
            #self.hs=self.Para0['Actively shearing zone thickness']
            self.EPermeability=self.Para0['Effective compressibility']
        except:
            print('No Dilatancy parameters or incomplete parameters.')

        try:
            #thermal pressurizationparameter
            self.Ifthermal=self.Para0['If thermal']
            self.cth=self.Para0['Thermal diffusivity']
            self.At=self.Para0['Ratio of thermal expansivity to compressibility']
            self.c=self.Para0['Heat capacity']
            
        except:
            print('No thermal parameters or incomplete parameters.')
        
        #self.useGPU=self.Para0['GPU']=='True'
        self.useC=self.Para0['Using C++ green function']=='False'
        
        #self.tf=2.0*self.Chyd/self.hs/self.hw
        self.Lt_jud=False

        
        if(jud_scalekm==False):
            nodelst=nodelst/1e3

        # nodelst0=np.copy(nodelst)/1e3*0.5      
        # outgeomesh('reg.msh',nodelst0,elelst)



        #jud_ele_order=False
        # get element label and element center coodinate
        eleVec,xg=readmsh.get_eleVec(nodelst,elelst,jud_ele_order)
        self.eleVec=eleVec
        self.elelst=elelst
        self.nodelst=nodelst
        self.xg=np.array(xg, dtype=np.float64)
        
        self.maxslipvque=deque(maxlen=20)
        self.val_nv=0
        
        

        
        self.htry=1e-3
        self.Cs=sqrt(self.mu/self.density)
        self.time=0
        
        #self.useGPU=self.Para0['GPU']=='True'
        #self.num_process=int(self.Para0['Processors'])
        #self.Batch_size=int(self.Para0['Batch_size'])
        self.YoungsM=self.mu*(3.0*self.lambda_+2.0*self.mu)/(self.lambda_+self.mu)
        self.possonratio=self.lambda_/2.0/(self.lambda_+self.mu)
        
        # log_file = os.path.join('run_pyquake3d.log')
        # if os.path.exists(log_file):
        #     os.remove(log_file)
        # logging.basicConfig(
        #     level=logging.INFO,
        #     format='%(asctime)s - %(levelname)s - %(message)s',
        #     handlers=[
        #         logging.FileHandler(log_file, encoding='utf-8'),
        #         logging.StreamHandler()
        #     ]
        # )
        self.init_ftc()
        
        
        print('First Lamé constants',self.lambda_)
        print('Shear Modulus',self.mu)
        print('Youngs Modulus',self.YoungsM)
        print('Poissons ratio',self.possonratio)
        
        self.Init_condition()

        #self.station_data = []
        
            
        self.fault_station_index = []
        self.readstation()

        fname=self.mpioutdirectory+'/Init.vtu'
        self.writeVTU(fname,init=True)
        
        #self.calc_corefunc()
        #Calcultae Hmatrix structure
        #print('Calcultae Hmatrix structure..', flush=True)
        #self.tree_block=Hmat.createHmatrix(self.xg,self.nodelst,self.elelst,self.eleVec,self.mu,self.lambda_,self.halfspace_jud,plotHmatrix=self.hmatrix_mpi_plot)
        #self.tree_block=Hmat.createHmatrix(self.xg,self.nodelst,self.elelst,self.eleVec,self.Para0)

        print('Number of Node',nodelst.shape, flush=True)
        print('Number of Element',elelst.shape, flush=True)
        

        

        self.state_file='./state.txt'
        # First open: use "w" mode to clear the old file
        file = open(self.mpioutdirectory+'/'+self.state_file, "w", encoding="utf-8")

        file.write('Program start time: %s\n'%str(datetime.now()))
        file.write('Input msh geometry file dir:%s\n'%self.dirname)
        file.write('Input parameter file dir:%s\n'%self.dirname)
        file.write('Number of Node:%d\n'%nodelst.shape[0])
        file.write('Number of Element:%d\n'%elelst.shape[0])
        file.write('Cs:%f\n'%self.Cs)
        file.write('First Lamé constants:%f\n'%self.lambda_)
        file.write('Shear Modulus:%f\n'%self.mu)
        
        file.write('Youngs Modulus:%f\n'%self.YoungsM)
        file.write('Poissons ratio:%f\n'%self.possonratio)
        file.write('maximum element size:%f\n'%self.maxsize)
        file.write('average elesize:%f\n'%self.ave_elesize)
        file.write('Critical nucleation size:%f\n'%self.hRA)
        file.write('Cohesive zone::%f\n'%self.A0)
        if(self.Regularized_fault_zone>0):
            file.write('Using regularized solution:: True\n')
        else:
            file.write('Using regularized solution:: False\n')

    
    def regularized_2d_kernel(self,y, epsilon):
        """Dimension-reduced regularized kernel evaluated along Y."""

        return (
            3.0 * epsilon**4
            / (4.0 * (y**2 + epsilon**2) ** (5.0 / 2.0))
        )
        
    
    def monitor_total_memory(self,comm, prefix="Total Memory"):
        """
        Monitor memory usage across all processes and aggregate total usage to the root process.
        Only displays total memory (RSS and VMS) without local per-rank details.
        
        :param comm: MPI communicator (e.g., MPI.COMM_WORLD or self.cart_comm)
        :param prefix: Print prefix for logging
        """
        rank = comm.Get_rank()
        size = comm.Get_size()
        
        # Each process gets local memory usage (in MB)
        gc.collect()  # Force garbage collection for more accurate peak value
        process = psutil.Process(os.getpid())
        local_rss = process.memory_info().rss / 1024 / 1024  # Physical memory (RSS)
        local_vms = process.memory_info().vms / 1024 / 1024  # Virtual memory (VMS)
        
        # MPI reduction: Sum local values to get total
        total_rss = comm.reduce(local_rss, op=MPI.SUM, root=0)
        total_vms = comm.reduce(local_vms, op=MPI.SUM, root=0)
        
        # Root process prints only aggregated totals
        if rank == 0:
            print(f"{prefix} | Total RSS (all {size} processes): {total_rss:.2f} MB")
            print(f"{prefix} | Total VMS (all {size} processes): {total_vms:.2f} MB")
            print(f"{prefix} | Average per process: RSS {total_rss / size:.2f} MB | VMS {total_vms / size:.2f} MB")
            file = open(self.mpioutdirectory+'/'+self.state_file, "a", encoding="utf-8")
            file.write(f"{prefix} | Total RSS (all {size} processes): {total_rss:.2f} MB\n")
            file.write(f"{prefix} | Total VMS (all {size} processes): {total_vms:.2f} MB\n")
            file.write(f"{prefix} | Average per process: RSS {total_rss / size:.2f} MB | VMS {total_vms / size:.2f} MB\n")
            file.flush()

        return total_rss, total_vms  # Return totals (meaningful only on root; None on others)

    def collect_blocks(self,block,rankrow=0,rankcol=0):
        """ Recursively traverse all leaf nodes and collect blocks that need to calculate ACA """
        blocks_to_process = []
        def traverse(block):
            if block.is_leaf():
                block.rank_row=rankrow
                block.rank_col=rankcol
                blocks_to_process.append(block)
            else:
                for child in block.children:
                    traverse(child)
        traverse(block)
        return blocks_to_process

    def deploy_Hmatrix(self, HMobj):
        self.Lt_jud = HMobj.Lt_jud
        self.tree_block = HMobj.tree_block
        if not self.Lt_jud:
            return

        self.dims = HMobj.dims
        config.init_cart(self.dims, periods=[False, False], reorder=False)
        self.cart_comm = config.get_cart()
        self.row_comm = self.cart_comm.Sub(remain_dims=[False, True])
        cart_rank = self.cart_comm.Get_rank()
        row, col = self.cart_comm.Get_coords(cart_rank)
        self.diag_comm = comm.Split(0 if col == 0 else MPI.UNDEFINED, key=cart_rank)
        self.root_block = HMobj.root_block
        self.LTMtree_block_lst = HMobj.LTMtree_block_lst
        self.cart_coords = HMobj.cart_coords

        row_groups = {}
        for block, (row_id, _) in zip(self.collect_blocks(self.root_block), self.cart_coords):
            row_groups[int(row_id)] = np.asarray(block.row_cluster, dtype=np.intp)
        self.local_index = row_groups[row]
        self._ltm_element_row = np.empty(len(self.xg), dtype=np.intp)
        for row_id, indices in row_groups.items():
            self._ltm_element_row[indices] = row_id

    def writestate(self, msg: str):
        # For subsequent writes, use append mode
        with open(self.filepath, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    def _prepare_surface_output(self):
        self._surface_series = None
        self._elastic_surface = None
        if rank == 0 and self.Para0.get('output_surface_displacement', False):
            self._surface_initial_slip = np.column_stack((self.slip1, self.slip2))

    def _surface_output_fields(self, displacement, velocity):
        from pyquake3d.surface_output import ElasticSurface

        if self._elastic_surface is None:
            self._elastic_surface = ElasticSurface(
                self.nodelst[self.elelst-1], self.eleVec, self.lambda_, self.mu, self.halfspace_jud,
                self.Para0.get('output_surface_spacing_km', 4.) * 1000.,
                self.Para0.get('output_surface_padding_km', 40.) * 1000.,
            )
        surface = self._elastic_surface
        fields = {}
        if displacement:
            actual_slip = np.column_stack((self.slip1, self.slip2)) - self._surface_initial_slip
            fields['displacement'] = (surface.response(actual_slip), None)
        if velocity:
            actual_rate = np.column_stack((self.slipv1, self.slipv2))
            fields['velocity'] = (surface.response(actual_rate), None)
        return surface.east, surface.north, fields

    def _surface_output_due(self, step):
        displacement = self.Para0.get('output_surface_displacement', False)
        velocity = self.Para0.get('output_surface_velocity', False)
        return (displacement or velocity) and step % int(self.Para0['outsteps']) == 0

    def _output_surface_at_step(self, step):
        if self._surface_output_due(step):
            self._write_surface_output(step)

    def _write_surface_output(self, step):
        displacement = self.Para0.get('output_surface_displacement', False)
        velocity = self.Para0.get('output_surface_velocity', False)
        error = None
        if rank == 0:
            try:
                from pyquake3d.surface_output import SurfaceSeries

                east, north, fields = self._surface_output_fields(displacement, velocity)
                if self._surface_series is None:
                    self._surface_series = SurfaceSeries(os.path.join(self.mpioutdirectory, 'out_surface'),
                                                         east, north)
                self._surface_series.write(step, self.time, fields)
            except Exception as exc:
                error = f'{type(exc).__name__}: {exc}'
        error = comm.bcast(error, root=0)
        if error:
            raise RuntimeError('Surface output: ' + error)

    def start_LMT(self):
        return QDsim.start(self)

    def countblock(self):
        s=0
        for i in range(len(self.local_blocks)):
            s=s+len(self.local_blocks[i].row_cluster)
        return s

    
    def init_ftc(self):
        self.IfFTC=self.Para0.get('If FTC', False)
        # FTC RK error tolerances
        self.ftc_rtol = 1.0e-4
        self.ftc_atol = 1.0e-8
        
        if self.IfFTC:
            if not self.Ifthermal:
                raise ValueError(
                    'FTC requires "If thermal: True" '
                    'because Tcore is needed.'
                )

            self.ftc_dmu_max = self.Para0['FTC maximum weakening']
            self.ftc_Vw = self.Para0['FTC weakening velocity']
            self.ftc_L = self.Para0['FTC characteristic distance']

            # Low-velocity KQT
            self.ftc_k_low = self.Para0['FTC healing rate low velocity']
            self.ftc_Q_low = self.Para0['FTC activation energy low velocity']
            self.ftc_Tref_low_C = self.Para0['FTC reference temperature low velocity']

            # High-velocity KQT
            self.ftc_k_high = self.Para0['FTC healing rate high velocity']
            self.ftc_Q_high = self.Para0['FTC activation energy high velocity']
            self.ftc_Tref_high_C = self.Para0['FTC reference temperature high velocity']

            self.ftc_Vtransition = self.Para0['FTC KQT transition velocity']

            # Do not call this self.c.
            # self.c is already heat capacity.
            self.ftc_target = self.Para0.get('FTC residual target c', 0.0,)

            # Gas constant, J mol^-1 K^-1
            self.Rgas = 8.31446261815324
            for name in ('ftc_Vw', 'ftc_L', 'ftc_Vtransition'):
                value = getattr(self, name)
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f'{name} must be positive and finite.')
            for name in ('ftc_dmu_max', 'ftc_k_low', 'ftc_k_high', 'ftc_Q_low', 'ftc_Q_high', 'ftc_target'):
                value = getattr(self, name)
                if not np.isfinite(value) or value < 0:
                    raise ValueError(f'{name} must be nonnegative and finite.')
            for name in ('ftc_Tref_low_C', 'ftc_Tref_high_C'):
                value = getattr(self, name)
                if not np.isfinite(value) or value <= -273.15:
                    raise ValueError(f'{name} must be above absolute zero.')

    def start(self):
        start_time = MPI.Wtime()
        totaloutputsteps=int(self.Para0['totaloutputsteps']) #total time steps
        file = open(self.mpioutdirectory+'/'+self.state_file, "a", encoding="utf-8")
        SLIPV=[]
        Tt=[]
        #self.Init_mpi_local_variables()
        self.init_mpi_local_variables()
        self._prepare_surface_output()
        self.monitor_total_memory(comm, prefix=f"Init:")
        file.write('iteration time_step(s) maximum_slip1_rate(m/s) maximum_slip2_rate(m/s) time(s) time(d)\n')
        for i in range(totaloutputsteps):
        #for i in range(0):
            self.step=i
            if(i==0):#inital step length
                dttry=self.htry
            else:
                dttry=dtnext
            #dttry,dtnext=self.simu_forward_mpi_(dttry) #Forward modeling
            if(self.Lt_jud==False):
                dttry,dtnext=self.simu_forward_mpi_(dttry)
            else:
                dttry,dtnext=self.simu_forward_mpi_LTM(dttry)
            self._output_surface_at_step(i)
            #sim0.simu_forward(dttry)
            if(rank==0):
                year=self.time/(365.25*86400)
                #if(i%10==0):
                print('iteration:',i, flush=True)
                print('dt:',dttry,' max_vel:',np.max(np.abs(self.slipv)),' min_vel:',np.min(np.abs(self.slipv)),' Porepressure max:',np.max(self.P),' Porepressure min:',np.min(self.P),' dpdt_max:',np.max((self.dPdt0)),' dpdt_min:',np.min((self.dPdt0)),' Seconds:',self.time,'  Days:',self.time/3600/24,
                'year',year, flush=True)
                #Output screen information: Iteration; time step; slipv1; slipv2; second; hours
                file.write('%d %f %.16f %.16e %f %f\n' %(i,dttry,np.max(np.abs(self.slipv1)),np.max(np.abs(self.slipv2)),self.time,self.time/3600.0/24.0))
                file.flush()
                #f1.write('%d %f %f %f %.6e %.16e\n'%(i,dttry,sim0.time,sim0.time/3600.0/24.0,sim0.Tt[index1_],sim0.slipv[index1_]))
                #SLIP.append(sim0.slip)

                #Save slip rate and shear stress for each iteration
                SLIPV.append(self.slipv)
                #Tt.append(self.Tt)
                
                # if(sim0.time>60):
                #     break
                #Output vtk once every outsteps
                outsteps=int(self.Para0['outsteps'])
                directory=self.mpioutdirectory+'/out_vtu'
                if not os.path.exists(directory):
                    os.mkdir(directory)
                #output slipv and Tt
                if(i%outsteps==0):
                    #SLIP=np.array(SLIP)
                    SLIPV=np.array(SLIPV)
                    Tt=np.array(Tt)
                    if(self.Para0['outputSLIPV']==True):
                        directory1=self.mpioutdirectory+'/out_slipvTt'
                        if not os.path.exists(directory1):
                            os.mkdir(directory1)
                        np.save(directory1+'/slipv_%d'%i,SLIPV)
                    # if(self.Para0['outputTt']==True):
                    #     directory1=self.mpioutdirectory+'/out_slipvTt'
                    #     if not os.path.exists(directory1):
                    #         os.mkdir(directory1)
                    #     np.save(directory1+'/Tt_%d'%i,Tt)


                    #SLIP=[]
                    SLIPV=[]
                    #Tt=[]
                    #output vtk
                    if(self.Para0['outputvtu']==True):
                        #print('!!!!!!!!!!!!!!!!!!!!!!!!!')
                        fname=directory+'/step'+str(i)+'.vtu'
                        self.writeVTU(fname)
                    # if(self.Para0['outputmatrix']==True):
                    #     fname='step'+str(i)
                    #     self.writeVTU(fname)
                   

        end_time = MPI.Wtime()
        profile = np.array([
            end_time - start_time,
            self.mpi_mvm_compute_time,
            self.mpi_velocity_reduce_time,
            self.mpi_rate_reduce_time,
            float(self.mpi_mvm_calls),
        ], dtype=np.float64)
        profiles = comm.gather(profile, root=0)
        #print(f"rank {rank} computation time: {self.compute_time:.6f} sec")
        if rank == 0:
            profiles = np.asarray(profiles)
            names = ('program', 'rk_mvm_compute', 'velocity_allreduce',
                     'rate_allreduce', 'rk_mvm_calls')
            for column, name in enumerate(names):
                values = profiles[:, column]
                mean = values.mean()
                print(f"MPI_PROFILE {name} min={values.min():.6f} "
                      f"mean={mean:.6f} max={values.max():.6f} "
                      f"max_over_mean={values.max()/mean if mean else 1.0:.6f}")
            print(f"Program run time: {end_time - start_time:.6f} sec")
            print(f"communication time: {self.comm_time:.6f} sec")
            print(f"Matrix product computation time: {self.compute_time:.6f} sec")
            print(f"Rugger-Kutta iteration time: {self.RK_time:.6f} sec")
            timetake=end_time - start_time
            file.write(f"Program run time: {end_time - start_time:.6f} sec")
            file.write(f"communication time: {self.comm_time:.6f} sec")
            file.write(f"Matrix product computation time: {self.compute_time:.6f} sec")
            file.write(f"Rugger-Kutta iteration time: {self.RK_time:.6f} sec")
            file.write('Program end time: %s\n'%str(datetime.now()))
            #file.write("Time taken: %.2f seconds\n"%timetake)
            file.close()
            #print('menmorary:',s*6)

    
    #Determine whether Hmatrix has been calculated. If it has been calculated, read it directly
    def get_block_core(self):
        jud_coredir=True
        #directory = 'surface_core'
        
        if os.path.exists(self.Corefunc_directory):
            file_path = os.path.join(self.Corefunc_directory, 'blocks_to_process.joblib')
            if not os.path.exists(file_path):
                jud_coredir=False
        else:
            os.mkdir(self.Corefunc_directory)
            jud_coredir=False
        blocks_to_process=[]
        if(jud_coredir==True):
            blocks_to_process = joblib.load(self.Corefunc_directory+'/blocks_to_process.joblib')
        #make sure all submatices are loaded
        self.blocks_to_process=blocks_to_process
        for i in range(len(blocks_to_process)):
            if(hasattr(blocks_to_process[i], 'judproc') and blocks_to_process[i].judproc==False):
                jud_coredir=False
                break
        return jud_coredir,blocks_to_process
        # elif():
        #     self.tree_block.parallel_traverse_SVD(comm, rank, size)

    def get_block_LTMcore(self):
        jud_coredir=True
        #directory = 'surface_core'
        dir_exists = False
        cart_rank = self.cart_comm.Get_rank()
        if cart_rank == 0:
            if not os.path.exists(self.Corefunc_directory):
                os.mkdir(self.Corefunc_directory)   
                jud_coredir=False
            dir_exists = True 
        
        dir_exists = comm.bcast(dir_exists, root=0)
        comm.Barrier()
        
        if(dir_exists==True):
            file_path = os.path.join(self.Corefunc_directory, 'blocks_to_process%d.joblib'%cart_rank)
            if not os.path.exists(file_path):
                jud_coredir=False
        
        if(jud_coredir==True):
            blocks_to_process = joblib.load(self.Corefunc_directory+'/blocks_to_process%d.joblib'%cart_rank)
            #make sure all submatices are loaded
            self.local_blocks=blocks_to_process
            #print(type(self.local_blocks),len(self.local_blocks))
            for i in range(len(blocks_to_process)):
                if(hasattr(blocks_to_process[i], 'judproc') and blocks_to_process[i].judproc==False):
                    jud_coredir=False
                    break
        return jud_coredir
        # sendbuf = np.array(jud_coredir, dtype='?')  # '?' = MPI_BOOL
        # #  root receive
        # if rank == 0:
        #     recvbuf_jud_coredir = np.empty(size, dtype='?')  # Receive size booleans
        # else:
        #     recvbuf_jud_coredir = None

        # #  Gather
        # comm.Gather(sendbuf, recvbuf_jud_coredir, root=0)

        # # root 
        # if rank == 0:
        #     #result_list = recvbuf_jud_coredir.tolist()  # Convert to Python list[bool]
        #     has_false = np.any(~recvbuf_jud_coredir)
            

    
    
    def parallel_cells_scatter_send(self,N,nsize=size):
        #N=len(self.eleVec)
        index0=np.arange(0,N,1)
        local_index = None
        if rank == 0:
            print('Assign cells for rank calculation:', N)
    
            # Manually distribute tasks evenly
            counts = [N // nsize] * nsize
            for i in range(N % nsize):
                counts[i] += 1
            task_chunks = []
            start = 0
            for c in counts:
                task_chunks.append(index0[start:start+c])
                start += c
            for i in range(1, nsize):
                comm.send(task_chunks[i], dest=i, tag=77)
            local_index = task_chunks[0] 
        else:
            #Non-zero process receiving tasks
            
            local_index = comm.recv(source=0, tag=77)
        #print('rank',rank,' cells for local rank calculation',len(local_index))
        return local_index

    

    def split_blocks_equally(self, blocks_to_process_row, n_splits):
        """Keep blocks in order and balance estimated dense/ACA matvec work."""
        weights = []
        for block in blocks_to_process_row:
            nr, nc = len(block.row_cluster), len(block.col_cluster)
            if getattr(block, 'judaca', False):
                weights.append(block.A.shape[1] * (3*nr + 2*nc))
            else:
                weights.append(6*nr*nc)
        cumulative = np.r_[0, np.cumsum(weights)]
        targets = np.linspace(0, cumulative[-1], n_splits + 1)
        right = np.searchsorted(cumulative, targets[1:-1], side='left')
        left = np.maximum(0, right - 1)
        cuts = np.r_[0, np.where(targets[1:-1]-cumulative[left] <= cumulative[right]-targets[1:-1],
                                 left, right), len(weights)]
        return [blocks_to_process_row[a:b] for a, b in zip(cuts[:-1], cuts[1:])]

    def parallel_LTMblock_assign(self, blocks_to_process):
        chunks = []
        if self.cart_comm.Get_rank() == 0:
            rows = [[] for _ in range(self.dims[0])]
            for block in blocks_to_process:
                rows[self._ltm_element_row[block.row_cluster[0]]].append(block)
            chunks = [self.split_blocks_equally(blocks, self.dims[1]) for blocks in rows]

        local_blocks = self.tree_block.parallel_block_scatter_send_(
            chunks, *self.dims, plotHmatrix=self.hmatrix_mpi_plot)
        self.local_slipv_index = (np.unique(np.concatenate([block.col_cluster for block in local_blocks]))
                                  if local_blocks else np.empty(0, dtype=np.intp))
        return local_blocks

    def get_LMTblocks(self):
        blocks_to_process=[]
        for i in range(len(self.LTMtree_block_lst)):
            blocks_=self.collect_blocks(self.LTMtree_block_lst[i].root_block,rankrow=self.cart_coords[i,0],rankcol=self.cart_coords[i,1])
            blocks_to_process.append(blocks_)
        return [item for sublist in blocks_to_process for item in sublist]
    
    #calculate greenfuncs accerlated by Hmatrix and MPI
    def calc_greenfuncs_mpi(self):
        # if(self.Lt_jud==True):
        #     rank = self.cart_comm.Get_rank()
        # bcast parameters to all ranks
        jud_coredir=None
        blocks_to_process=[]
        if(rank==0):
            #Determine whether Hmatrix has been calculated. If it has been calculated, read it directly
            jud_coredir,blocks_to_process=self.get_block_core()
            if self.Lt_jud and jud_coredir:
                # Older caches may have stale row labels, or blocks spanning the new row partition.
                jud_coredir = bool(blocks_to_process) and all(
                    np.all(self._ltm_element_row[block.row_cluster] ==
                           self._ltm_element_row[block.row_cluster[0]])
                    for block in blocks_to_process)
            print('jud_coredir',jud_coredir) #if saved corefunc
            if(jud_coredir==False):
                print('Start to calculate Hmatrix...')
            else:
                print('Hmatrix reading...')
                        
            #test green functions
            # x=np.ones(len(self.elelst))
            # start_time = time.time()
            # for i in range(1):
            #     y=self.tree_block.blocks_process_MVM(x,blocks_to_process,'A2d')
            #     #print(y[:20])
            #     #print(np.max(y))
            # end_time = time.time()
            # print(f"Green func calc_MVM_fromC Time taken: {end_time - start_time:.10f} seconds")

            #calculate memorary
            # s=0 
            # for i in range(len(blocks_to_process)):
            #     if(blocks_to_process[i].judaca==True):
            #         s1=blocks_to_process[i].A.nbytes/(1024*1024)
            #         s2=blocks_to_process[i].B.nbytes/(1024*1024)
            #         s=s+s1+s2
            #     else:
            #         s=s+blocks_to_process[i].Mf_A1s.nbytes/(1024*1024)*6
            # print('memorary:',s)
        
        jud_coredir = comm.bcast(jud_coredir, root=0)
        
        if(jud_coredir==False):#Calculate green functions and compress in Hmatrix
            #sim0.local_blocks=sim0.tree_block.parallel_traverse_SVD(sim0.Para0['Corefunc directory'],plotHmatrix=sim0.Para0['Hmatrix_mpi_plot'])
            
            if(rank==0):
                #Assign tasks for calculating green functions
                if(self.Lt_jud==True):
                    print('Assign tasks for lattice Hmatrix')
                    blocks_to_process=self.get_LMTblocks()
                self.tree_block.master(self.Para0['Corefunc directory'],blocks_to_process,size-1,save_corefunc=self.save_corefunc)
            else:
                #Calculat green functions
                self.tree_block.worker()
                #sim0.tree_block.master_scatter(sim0.Para0['Corefunc directory'],blocks_to_process,size)
                '''Assign forward modelling missions for each rank with completed blocks submatrice'''
            if(self.Lt_jud==False):
                self.local_blocks=self.tree_block.parallel_block_scatter_send(self.tree_block.blocks_to_process,plotHmatrix=self.Para0['Hmatrix_mpi_plot'])
            else:
                self.local_blocks=self.parallel_LTMblock_assign(self.tree_block.blocks_to_process)
        else:
            '''Assign forward modelling missions for each rank with completed blocks submatrice'''
            if(self.Lt_jud==False):
                
                self.local_blocks=self.tree_block.parallel_block_scatter_send(blocks_to_process,plotHmatrix=self.Para0['Hmatrix_mpi_plot'])
            else:
                self.local_blocks=self.parallel_LTMblock_assign(blocks_to_process)
       
        #if(self.Ifdila==True):
        #print('parallel_cells_scatter_send')
        
        if not self.Lt_jud:
            self.local_index = self.parallel_cells_scatter_send(len(self.eleVec), nsize=size)
        else:
            # Workers own their blocks after distribution; release the master's full cache.
            self.tree_block.blocks_to_process = []
            self.blocks_to_process = []
            self.__dict__.pop('_ltm_packet', None)


    def get_rotation1(self,x1):
        #print('x',x)
        xmin=0
        x=x1/1000
        if(x<70):
            theta=-65
        elif(x>=70.0 and x<85.0):
            # temx=((x-60.0)/10.0-1.0)*np.pi/2
            # theta=0.0-(sin(temx)+1.0)*12.5
            temx = ((x - 70.0) / 7.5 - 1.0)*np.pi / 2
            theta = -65- (sin(temx) + 1.0)*10.0
        else:
            theta=-85.0
        return theta

    

    def randompatch(self):
        xmin, xmax = -22, 22
        ymin, ymax = -28, -18

        # Generate N random points
        N = 25
        np.random.seed(42)
        x_random = np.random.uniform(xmin, xmax, N)*1e3
        y_random = np.random.uniform(ymin, ymax, N)*1e3
        sizeR_random=np.random.uniform(0.7, 2.0, N)*1e3

        for i in range(N):
            nuclearloc=[x_random[i],0,y_random[i]]
            distem=np.linalg.norm(self.xg-nuclearloc,axis=1)
            index1=np.where(distem<sizeR_random[i])[0]
            #print(len(index1),sizeR_random[i])
            self.a[index1]=0.01
            self.b[index1]=0.025
            self.dc[index1]=0.015
            #print(nuclearloc)
    
    #calc_nucleaszie and cohesivezone
    def calc_nucleaszie_cohesivezone(self):
        maxsize=0
        elesize=[]
        for i in range(len(self.eleVec)):
            P1=np.copy(self.nodelst[self.elelst[i,0]-1])
            P2=np.copy(self.nodelst[self.elelst[i,1]-1])
            P3=np.copy(self.nodelst[self.elelst[i,2]-1])
            sizeA=np.linalg.norm(P1-P2)
            sizeB=np.linalg.norm(P1-P3)
            sizeC=np.linalg.norm(P2-P3)
            size0=np.max([sizeA,sizeB,sizeC])
            if(size0>maxsize):
                maxsize=size0
            elesize.append(size0)
        elesize=np.array(elesize)
        self.maxsize=maxsize
        self.ave_elesize=np.mean(elesize)
        b=np.max(self.b)
        a=np.min(self.a)
        #b=0.024
        #a=0.0185
        #b=0.025
        #a=0.01
        sigma=np.mean(self.Tno*1e6)
        #print(self.Tno)
        L=np.min(self.dc)
        #L=0.015
        #print('L:',L)
        print('a,b,L:',a,b,L)
        self.hRA=2.0/np.pi*self.mu*b*L/(b-a)/(b-a)/sigma
        self.hRA=self.hRA*np.pi*np.pi/4.0
        self.A0=9.0*np.pi/32*self.mu*L/(b*sigma)
        
        print('maximum element size',maxsize, flush=True)
        print('average elesize',self.ave_elesize, flush=True)
        print('Critical nucleation size',self.hRA, flush=True)
        print('Cohesive zone:',self.A0, flush=True)
        return maxsize
    
    #set heterogeneous plate slip rate
    def Grad_slpv_con(self,const):
        self.slipvC=np.ones(len(self.xg))*self.Vpl_con
        Vpl_min=1e-16
        if(const==False):
            for i in range(len(self.xg)):
                if(self.xg[i,2]<-5000):
                    self.slipvC[i]=self.Vpl_con
                else:
                    self.slipvC[i]=Vpl_min+abs(self.xg[i,2])/5000.0*(self.Vpl_con-Vpl_min)

    #set heterogeneous normal stress
    def Tn_edge(self):
        np.random.seed(42) 
        #self.Tno[i]=self.Tno[i]*exp(dis1)
        
        boundary_edges,boundary_nodes=find_boundary_edges_and_nodes(self.elelst)
        
        boundary_coord=self.nodelst[boundary_nodes-1]
        index_surface=np.where(np.abs(boundary_coord[:,2]-0.0)<1e-5)[0]
        index_b=np.arange(0,len(boundary_coord),1)
        index_sb=np.setdiff1d(index_b,index_surface)
        boundary_coord_sb=boundary_coord[index_sb]
        Wedge=0.1*2.0*1e-2
        edTno=self.Tno[0]*0.7
        maxTno=self.Tno[0]
        Tno1=np.copy(self.Tno)
        index1=[]
        index0=[]
        for i in range(len(self.xg)):
            coords1=np.array([self.xg[i]])
            #print(coords1.shape, boundary_coord.shape)
            distem=find_min_euclidean_distance(coords1, boundary_coord_sb)
            dis=distem/Wedge
            
            if(dis<1.0):
                #self.a[i]=aVs-(aVs-aVw)*dis1
                self.Tno[i]=edTno-(edTno-maxTno)*dis
            else:
                index0.append(i)
                
        #print('index1',len(index1))
        index1=np.arange(0,len(self.Tno),1)
        Ns=len(self.Tno)
        sample = np.random.choice(index1, size=Ns, replace=False)
        #arr = np.random.normal(loc=0.0, scale=0.3, size=100)
        arr = np.random.uniform(low=-0.5, high=0.5, size=Ns)
        for i in range(Ns):
            j=sample[i]
            Tno1[j]=self.Tno[j]+self.Tno[j]*arr[i]
        
        Xmin=np.min(self.xg[:,0])
        Xmax=np.max(self.xg[:,0])
        Y=self.xg[:,1]
        #y1=np.max(self.xg[:,1])-self.xg[:,1]
        #Y=np.stack((y1, self.xg[:,2]), axis=1) 
        #Y = np.linalg.norm(Y, axis=1)
        Ymin=np.min(Y)
        Ymax=np.max(Y)
        xi = np.linspace(Xmin, Xmax, 100)
        yi = np.linspace(Ymin, Ymax, 100)
        #print(Xmin, Xmax,Ymin, Ymax)
        Xi, Yi = np.meshgrid(xi, yi)
        

        # The interpolation result is a 2D array
        Si = griddata((self.xg[:,0], self.xg[:,1]), Tno1, (Xi, Yi), method='nearest')  # <<< This is Si

        # It can then be used for filtering
        from scipy.ndimage import gaussian_filter
        smooth_full = gaussian_filter(Si, sigma=4.0)
        #print('smooth_full',np.max(smooth_full))
        # plt.pcolor(smooth_full)
        # plt.savefig('1.png')
        # plt.show()
        
        #pt = np.array([[self.xg[:,0], self.xg[:,1]]])
        points=np.stack((Xi.flatten(), Yi.flatten()), axis=1) 
        #print(points.flatten())
        val = griddata(points, smooth_full.flatten(), self.xg[:,[0,1]], method='nearest')
        nan_indices = np.where(np.isnan(val))[0]
        val[nan_indices]=self.Tno[nan_indices]
        self.Tno[index0]=val[index0]
        
        #print('self.Tno',np.max(self.Tno),self.xg.shape,self.Tno)

        
        
    def getpatchs(self):
        Pcell=[26585,26933,34668,26296,26410,18719]
        #Pcell=[86595,169419,135384,110925,142049,178840]
        #Pcell=[64274,65260,72540,103871,87141,92757]
        xg0=self.xg[Pcell]
        np.random.seed(42)
        xmin, xmax=1.5,3
        N=6
        R_random = np.random.uniform(xmin, xmax, N)*1e3
        for i in range(len(self.xg)):
            #tem=min(self.xg[i,0]-xmin,xmax-self.xg[i,0],self.xg[i,2]-zmin,zmax-self.xg[i,2],Wedge)/Wedge
            coords1=np.array([self.xg[i]])
            #distem=find_min_euclidean_distance(coords1, boundary_coord_sb)
            #print(coords1.shape, boundary_coord.shape)
            ratio_arr=[]
            for j in range(N):
                diff = coords1 - xg0[j]  # Broadcasting: subtracts xg0 from each row
                distances = np.sqrt(np.sum(diff**2, axis=1))
                ratio=distances/R_random[j]
                ratio_arr.append(ratio)
            # distances = np.sqrt(np.sum((coords1 - xg0)**2, axis=1))
            # min_distance = distances.min()
            minratio=np.min(ratio_arr)

            if(minratio<1.0):
                #print(i)
                self.a[i]=0.01
                self.b[i]=0.035
                #self.slipv[i]=self.Vpl_con
                self.dc[i]=0.035


    #set initial condition
    def Init_condition(self):
        N=len(self.eleVec)
        self.Relerrormax1_last=0
        self.Relerrormax2_last=0
        self.Tt1o=np.zeros(N)
        self.Tt2o=np.zeros(N)
        self.Tno=np.zeros(N)
        self.fix_Tn=self.Para0['Fix_Tn']
        ssv_scale=self.Para0['ssv_scale']
        ssh1_scale=self.Para0['ssh1_scale']
        ssh2_scale=self.Para0['ssh2_scale']
        trac_nor=self.Para0['Vertical principal stress value']
        
        
        
        
        self.P0=0
        self.P=np.zeros(N)
        self.dPdt0=np.zeros(N)
        
        self.local_index=np.arange(0,N,1)
        
        c=1e-2
        scaleC=0.001
        num=60
        ymax=100
        if(self.Ifdila==True):
            
            self.hs=self.Para0['Shearing zone width']*np.ones(N)
            self.P0=self.Para0['Constant porepressure']
            self.P=np.ones(N)*self.Para0['Initial porepressure']
            # self.yp=np.logspace(start=-3, stop=10, num=num, base=10)
            # self.zp=np.log(1+self.yp/c)
            # self.zp=np.linspace(log(c),log(30),num)
            # self.yp=-c+np.exp(self.zp)
            self.yp=np.logspace(start=log(scaleC*c), stop=log(ymax), num=num, base=np.e)-scaleC*c
            self.zp=np.log(c+self.yp)
            self.Parr=np.ones([N,num])*self.Para0['Initial porepressure']
            self.Pmatrix=np.zeros([num,num])
            self.Parr=self.Parr*1e6
            self.P0=self.P0*1e6
            self.P=self.P*1e6
            self.dTdtmatrix=np.zeros([N,num])
            self.Calc_Pmatrix()
            self.porosity=np.zeros(N)
            
            
        
        if(self.Ifthermal==True):
            self.hs=self.Para0['Shearing zone width']*np.ones(N)
            self.dTdt0=np.zeros(N)
            self.T0=self.Para0['Initial temperature']
            self.Tempe=np.ones(N)*self.Para0['Background temperature']
            #self.halfwidth=self.Para0['Half width']
            self.yp=np.logspace(start=log(scaleC*c), stop=log(ymax), num=num, base=np.e)-scaleC*c
            self.zp=np.log(c+self.yp)
            self.Tempearr=np.ones([N,num])*self.T0
            self.Tmatrix=np.zeros([num,num])
            self.dTdtmatrix=np.zeros([N,num])
            self.Calc_Tmatrix()
            #print(self.yp,self.zp)

            # self.Ifthermal=self.Para0['If thermal']
            # self.cth=self.Para0['Thermal diffusivity']
            # self.At=self.Para0['Ratio of thermal expansivity to compressibility']
            # self.c=self.Para0['Heat capacity']
            # self.T0=self.Para0['Initial temperature']
        
        if(self.IfFTC==True):
            self.ftc_Vw = np.full(N,self.ftc_Vw,dtype=np.float64)
            
        traction=[]
        #print('trac_nor',trac_nor)
        for i in range(N):
            if(self.Para0['Vertical principal stress value varies with depth']==True):
                turning_dep=self.Para0['Turnning depth']
                ssv= -self.xg[i,2]/turning_dep+0.2
                if(ssv>1.0):
                    ssv=1.0
                #ssv=ssv*1e6
                ssv=trac_nor*ssv*ssv_scale
            else:
                ssv=trac_nor*ssv_scale
            ssh1=-ssv*ssh1_scale
            ssh2=-ssv*ssh2_scale
            ssv=-ssv
            #ssv= -xg3[i]*maxside/5.;
            #Ph1ang=self.get_rotation1(self.xg[i,0])
            #Ph1ang=np.pi/180.*Ph1ang
            Ph1ang=self.Para0['Angle between ssh1 and X-axis']
            Ph1ang=np.pi/180.*Ph1ang
            v11=cos(Ph1ang)
            v12=-sin(Ph1ang)
            v21=sin(Ph1ang)
            v22=cos(Ph1ang)
            Rmatrix=np.array([[v11,v12],[v21,v22]])
            Pstress=np.array([[ssh1,0],[0,ssh2]])
            stress=np.dot(np.dot(Rmatrix,Pstress),Rmatrix.transpose())
            stress3D=np.array([[stress[0][0],stress[0][1],0],[stress[1][0],stress[1][1],0],[0,0,ssv]])
            
            # asd=np.array([0,1,1])
            # asd1=np.array([0,-1,-1])
            # t1=np.dot(stress3D,asd)
            # t2=np.dot(stress3D,asd1)

            # print(t1-np.dot(t1,asd)*asd,t2-np.dot(t2,asd1)*asd1)
            #project stress tensor into fault surface
            #Me=self.eleVec[i].reshape([3,3])
            #T_global=np.dot(Me.transpose(),T_local)
            tra=np.dot(stress3D,self.eleVec[i,-3:])
            
            #print(tra)
            ev11,ev12,ev13=self.eleVec[i,0],self.eleVec[i,1],self.eleVec[i,2]
            ev21,ev22,ev23=self.eleVec[i,3],self.eleVec[i,4],self.eleVec[i,5]
            ev31,ev32,ev33=self.eleVec[i,6],self.eleVec[i,7],self.eleVec[i,8]
            #print('ev11,ev12,ev13 ',ev11,ev12,ev13)
            #print('ev21,ev22,ev23 ',ev21,ev22,ev23)
            self.Tt1o[i]=tra[0]*ev11+tra[1]*ev12+tra[2]*ev13
            self.Tt2o[i]=tra[0]*ev21+tra[1]*ev22+tra[2]*ev23
            self.Tno[i]=tra[0]*ev31+tra[1]*ev32+tra[2]*ev33

            traction.append(tra-self.Tno[i]*self.eleVec[i,-3:])
            #print(self.Tt1o[i],self.Tt2o[i],self.Tno[i])
            
            solve_normal=self.Para0['Normal traction solved from stress tensor']
            if(solve_normal==False):
                self.Tno[i]=ssv

            
            
        
        self.Tno=np.abs(self.Tno)
        self.Tt=np.sqrt(self.Tt1o*self.Tt1o+self.Tt2o*self.Tt2o)
        tem=self.Tt/self.Tno
        x=self.Tt1o/(self.Tt+1e-5)
        y=self.Tt2o/(self.Tt+1e-5)
        solve_shear=self.Para0['Shear traction solved from stress tensor']
        solve_normal=self.Para0['Normal traction solved from stress tensor']
        if(self.Para0['Rake solved from stress tensor']==True):
            self.rake=np.arctan2(y,x)
            print('rake:',self.rake*180.0/np.pi)
        else:
            self.rake=np.ones(len(self.Tt))*self.Para0['Fix_rake']
            self.rake=self.rake/180.0*np.pi
        
        if(solve_normal==False and self.Para0['Vertical principal stress value varies with depth']!=True):
            self.Tno=np.ones(len(self.Tno))*trac_nor
        
        #self.rake=np.ones(len(x))*35.0/180.0*np.pi
        self.vec_Tra=np.array([x,y]).transpose()
        
        #print(self.Tt1o)
        #print(np.max(tem),np.min(tem))
        if(self.Para0['Initlab']==True):
            self.Tn_edge()

        T_globalarr=[]
        N=self.Tt1o.shape[0]
        self.Vpl_con=1e-6
        self.Vpl_con=self.Para0['Plate loading rate']
        self.Grad_slpv_con(const=True)

        self.Vpls=np.zeros(N)
        self.Vpld=np.zeros(N)
        
        self.shear_loadingS=np.zeros(N)
        self.shear_loadingD=np.zeros(N)
        self.shear_loading=np.zeros(N)
        self.normal_loading=np.zeros(N)

        self.V0=self.Para0['Reference slip rate']
        # self.dc=np.ones(N)*0.01
        # self.f0=np.ones(N)*0.4
        self.dc=np.ones(N)*0.02
        self.f0=np.ones(N)*self.Para0['Reference friction coefficient']
        self.a=np.zeros(N)
        self.b=np.ones(N)*0.03

        self.slipv1=np.zeros(N)
        self.slipv2=np.zeros(N)
        #self.slipv=np.ones(N)*self.Vpl_con
        self.slipv=np.copy(self.slipvC)
        self.slip1=np.zeros(N)
        self.slip2=np.zeros(N)
        self.slip=np.zeros(N)

        self.ftc = np.zeros(N, dtype=np.float64)

        self.arriT=np.ones(N)*1e9

        
        if(self.InputHetoparamter==True):
            self.read_parameter(self.Para0['Inputparamter file'])
            #print(min(self.xg[i,0]-xmin,xmax-self.xg[i,0],self.xg[i,2]-zmin,zmax-self.xg[i,2],Wedge)/Wedge)
            #self.randompatch()
            self.maxslipv0=np.max(self.slipv)
            self.rake0=np.copy(self.rake)
            self.calc_nucleaszie_cohesivezone()
        else:
            ave_elesize=100
            nodeexclude_indexf=np.where(np.abs(self.nodelst[:,2])<ave_elesize*0.5)[0]

            nodeexclude_index=nodeexclude_indexf+1
            #boundary_edges,boundary_nodes=find_boundary_edges_and_nodes(self.elelst)
            #boundary_edges,boundary_nodes=find_boundary_edges_and_nodes(self.elelst,nodeexclude_index)

           
            boundary_edges,boundary_nodes=find_boundary_edges_and_nodes(self.elelst)
            
            boundary_coord=self.nodelst[boundary_nodes-1]
            index_surface=np.where(np.abs(boundary_coord[:,2]-0.0)<1e-5)[0]
            index_b=np.arange(0,len(boundary_coord),1)
            index_sb=np.setdiff1d(index_b,index_surface)
            boundary_coord_surface=boundary_coord[index_surface]
            boundary_coord_sb=boundary_coord[index_sb]
            #print(boundary_coord.shape,boundary_nodes.shape)

            xmin,xmax=np.min(self.xg[:,0]),np.max(self.xg[:,0])
            ymin,ymax=np.min(self.xg[:,1]),np.max(self.xg[:,1])
            zmin,zmax=np.min(self.xg[:,2]),np.max(self.xg[:,2])

            nux=self.Para0['Nuclea_posx']
            nuy=self.Para0['Nuclea_posy']
            nuz=self.Para0['Nuclea_posz']
            nuclearloc=np.array([nux,nuy,nuz])
            #nuclearloc=np.array([-20000,0,-20000])
            Wedge=self.Para0['Widths of VS region']
            Wedge_surface=self.Para0['Widths of surface VS region']
            self.localTra=np.zeros([N,2])
            transregion=self.Para0['Transition region from VS to VW region']
            aVs=self.Para0['Rate-and-state parameters a in VS region']
            bVs=self.Para0['Rate-and-state parameters b in VS region']
            dcVs=self.Para0['Characteristic slip distance in VS region']
            aVw=self.Para0['Rate-and-state parameters a in VW region']
            bVw=self.Para0['Rate-and-state parameters b in VW region']
            dcVw=self.Para0['Characteristic slip distance in VW region']

            aNu=self.Para0['Rate-and-state parameters a in nucleation region']
            bNu=self.Para0['Rate-and-state parameters b in nucleation region']
            dcNu=self.Para0['Characteristic slip distance in nucleation region']
            slivpNu=self.Para0['Initial slip rate in nucleation region']
            Set_nuclear=self.Para0['Set_nucleation']==True
            Radiu_nuclear=self.Para0['Radius of nucleation']
            ChangefriA=self.Para0['ChangefriA']==True

            for i in range(self.Tt1o.shape[0]):
                #tem=min(self.xg[i,0]-xmin,xmax-self.xg[i,0],self.xg[i,2]-zmin,zmax-self.xg[i,2],Wedge)/Wedge
                coords1=np.array([self.xg[i]])
                #print(coords1.shape, boundary_coord.shape)
                distem=find_min_euclidean_distance(coords1, boundary_coord_sb)
                dis=distem/Wedge
                dis_surface=np.copy(dis)
                dis1=(distem-Wedge)/transregion
                if(len(boundary_coord_surface)>10):  #in case there is free surface
                    distem_surface=find_min_euclidean_distance(coords1, boundary_coord_surface)
                    dis_surface=distem_surface/Wedge_surface
                    dis1=min(distem-Wedge,distem_surface-Wedge_surface)/transregion
                nuclearregion=1.0-transregion
                

                if(dis<1.0 or dis_surface<1.0):
                    self.a[i]=aVs
                    self.b[i]=bVs
                    #self.slipv[i]=self.Vpl_con
                    self.dc[i]=dcVs
                
                elif(dis1<1.0):
                    
                    if(ChangefriA==True):
                        self.a[i]=aVs-(aVs-aVw)*dis1
                        self.b[i]=bVs
                    else:
                        self.a[i]=aVs
                        self.b[i]=bVs-(bVs-bVw)*dis1
                    #self.slipv[i]=self.Vpl_con
                    self.dc[i]=dcVs
                    
                
                else:
                    self.a[i]=aVw
                    self.b[i]=bVw
                    self.dc[i]=dcVw
                    #self.slipv[i]=self.Vpl_con
                    # self.Tt1o[i]=self.Tt1o[i]*2
                    # self.Tt2o[i]=self.Tt2o[i]*2
                

                
                
                distem=np.linalg.norm(self.xg[i]-nuclearloc)

                if(distem<Radiu_nuclear and Set_nuclear==True):
                    self.slipv[i]=slivpNu
                    #self.slipv[i]=self.Vpl_con
                    self.dc[i]=dcNu
                    self.a[i]=aNu
                    self.b[i]=bNu


                
                T_local=np.zeros(3)
                T_local[0]=cos(self.rake[i])
                T_local[1]=sin(self.rake[i])
                Me=self.eleVec[i].reshape([3,3])
                T_global=np.dot(Me.transpose(),T_local)
                #print(self.Tt1o[i],self.Tt2o[i],T_global)
                T_globalarr.append(T_global)  
            self.T_globalarr=np.array(T_globalarr)
            
            #print(np.min(self.a))
            # self.Tt1o=self.Tt*np.cos(self.rake)
            # self.Tt2o=self.Tt*np.sin(self.rake)
            self.slipv1=self.slipv*np.cos(self.rake)+1e-16
            self.slipv2=self.slipv*np.sin(self.rake)+1e-16

            if(solve_shear==False):
                self.Tt=(self.Tno-self.P*1e-6)*self.a*np.arcsinh(self.slipv/(2.0*self.V0)*np.exp((self.f0+self.b*np.log(self.V0/self.slipvC))/self.a))
                
                #self.Tt=self.Tt*0.1
                #self.Tt1o=self.Tno*self.a*np.arcsinh(self.slipv1/(2.0*self.V0)*np.exp((self.f0+self.b*np.log(self.V0/self.Vpl_con))/self.a))
                #self.Tt2o=self.Tno*self.a*np.arcsinh(self.slipv2/(2.0*self.V0)*np.exp((self.f0+self.b*np.log(self.V0/self.Vpl_con))/self.a))
            
            

            x=np.cos(self.rake)
            y=np.sin(self.rake)
            self.vec_Tra=np.array([np.cos(self.rake),np.sin(self.rake)]).transpose()
            
            # x=self.Tt1o/self.Tt
            # y=self.Tt2o/self.Tt
            # self.vec_Tra=np.array([x,y]).transpose()
            #print(self.vec_Tra.shape)

            self.fric=self.Tt/(self.Tno-self.P*1e-6)
            
            self.state=np.log(np.sinh(self.Tt/(self.Tno-self.P*1e-6)/self.a)*2.0*self.V0/self.slipv)*self.a

            #self.Tt=self.Tt*0.98
            self.Tt1o=self.Tt*x
            self.Tt2o=self.Tt*y
            
            #self.state1=np.log(np.sinh(self.Tt1o/self.Tno/self.a)*2.0*self.V0/self.slipv1)*self.a
            #self.state2=np.log(np.sinh(self.Tt2o/self.Tno/self.a)*2.0*self.V0/self.slipv2)*self.a
            #print(np.max(self.state),np.min(self.state))
            self.maxslipv0=np.max(self.slipv)
            self.rake0=np.copy(self.rake)
            self.calc_nucleaszie_cohesivezone()
            #self.randompatch()
        
        #self.getpatchs()
        f=open(self.mpioutdirectory+'/Tvalue.txt','w')
        f.write('xg1,xg2,xg3,se1,se2,se3\n')
        for i in range(len(self.xg)):
            f.write('%f,%f,%f,%f,%f,%f\n' %(self.xg[i,0],self.xg[i,1],self.xg[i,2],traction[i][0],traction[i][1],traction[i][2]))
            #f.write('%f,%f,%f,%f,%f,%f\n' %(self.xg[i,0],self.xg[i,1],self.xg[i,2],self.T_globalarr[i,0],self.T_globalarr[i,1],self.T_globalarr[i,2]))
        
        f.close()
        
 
    #read vtk file for initial condition if it start from previous results
    def read_vtk(self,fname):
        #K=450
        #mesh0 = pv.read("examples/case1/out/step%d.vtk"%K)
        mesh0 = pv.read(fname)
        self.rake = mesh0.cell_data['rake[Degree]'].astype(np.float64) / 180.0 * np.pi
        self.Tt1o = mesh0.cell_data['Shear_1[MPa]'].astype(np.float64)
        self.Tt2o = mesh0.cell_data['Shear_2[MPa]'].astype(np.float64)
        self.Tt = mesh0.cell_data['Shear_[MPa]'].astype(np.float64)
        self.Tno = mesh0.cell_data['Normal_[MPa]'].astype(np.float64)

        self.slipv1 = mesh0.cell_data['Slipv1[m/s]'].astype(np.float64)
        self.slipv2 = mesh0.cell_data['Slipv2[m/s]'].astype(np.float64)
        self.slipv = mesh0.cell_data['Slipv[m/s]'].astype(np.float64)

        self.slip = mesh0.cell_data['slip[m]'].astype(np.float64)
        self.slip1 = mesh0.cell_data['slip1[m]'].astype(np.float64)
        self.slip2 = mesh0.cell_data['slip2[m]'].astype(np.float64)

        self.state = mesh0.cell_data['state'].astype(np.float64)
        self.fric = mesh0.cell_data['fric'].astype(np.float64)
        # self.a=mesh0.cell_data['a']
        # self.b=mesh0.cell_data['b']
        # self.dc=mesh0.cell_data['dc']

        if self.IfFTC and 'FTC' in mesh0.cell_data:
            self.ftc = mesh0.cell_data['FTC'].astype(np.float64)
        else:
            self.ftc = np.zeros_like(self.state,dtype=np.float64)


    #read initial condition from outside files
    def read_parameter(self,fname):
        f=open(self.dirname+'/'+fname,'r')
        values=[]
        for line in f:
            tem=line.split()
            tem=np.array(tem).astype(float)
            values.append(tem)
        f.close()

        values=np.array(values)
        Ncell=self.eleVec.shape[0]
        self.rake=values[:Ncell,0]/180.0*np.pi
        self.a=values[:Ncell,1]
        self.b=values[:Ncell,2]
        self.dc=values[:Ncell,3]
        self.f0=values[:Ncell,4]
        #self.Tt1o=values[:Ncell,5]*1e6
        #self.Tt2o=values[:Ncell,5]*0
        self.Tt=values[:Ncell,5]
        self.Tno=values[:Ncell,6]
        #self.slipv1=values[:Ncell,7]
        #self.slipv2=-values[:Ncell,7]*0.0
        self.slipv=values[:Ncell,7]
        #self.slipv=self.slipvC
        
        self.shear_loading=values[:Ncell,8]
        self.normal_loading=values[:Ncell,9]
        if self.IfFTC and values.shape[1] >= 13:
            self.ftc_Vw = values[:Ncell,12].copy()
            if not np.all(np.isfinite(self.ftc_Vw)) or np.any(self.ftc_Vw <= 0):
                raise ValueError('FTC weakening velocities (column 13) must be positive and finite.')

        try:
            self.P=values[:Ncell,10]*1e6
            self.hs=values[:Ncell,11]
        except:
            print('No external Initial porepressure and shear zone width data!')
        #     return

        #slipv1=1e-9
        #self.Tt=self.Tno*self.a*np.arcsinh(self.slipv/(2.0*self.V0)*np.exp((self.f0+self.b*np.log(self.V0/self.Vpl_con))/self.a))
        #self.Tt=np.sqrt(self.Tt1o*self.Tt1o+self.Tt2o*self.Tt2o)
        
        # x=self.Tt1o/self.Tt
        # y=self.Tt2o/self.Tt
        # self.rake=np.arctan2(y,x)
        #print(self.rake)
        #self.vec_Tra=np.array([x,y]).transpose()
        #print(self.vec_Tra.shape)
        #self.slipv=np.sqrt(self.slipv1*self.slipv1+self.slipv2*self.slipv2)

        
        x=np.cos(self.rake)
        y=np.sin(self.rake)
        #self.Tt1o=self.Tt*x
        #self.Tt2o=self.Tt*y+1.0
        self.slipv1=self.slipv*x+1e-16
        self.slipv2=self.slipv*y+1e-16

        #print(self.Tno.shape,self.a.shape,self.b.shape)
        self.vec_Tra=np.array([x,y]).transpose()
        self.Tt=(self.Tno-self.P*1e-6)*self.a*np.arcsinh(self.slipv/(2.0*self.V0)*np.exp((self.f0+self.b*np.log(self.V0/self.slipvC))/self.a))
        #self.Tt=self.Tno*self.a*np.arcsinh(self.slipv/(2.0*self.V0)*np.exp((self.f0+self.b*np.log(self.V0/self.slipvC))/self.a))
        #self.Tt1o=self.Tno*self.a*np.arcsinh(self.slipv1/(2.0*self.V0)*np.exp((self.f0+self.b*np.log(self.V0/self.Vpl_con))/self.a))
        #self.Tt2o=self.Tno*self.a*np.arcsinh(self.slipv2/(2.0*self.V0)*np.exp((self.f0+self.b*np.log(self.V0/self.Vpl_con))/self.a))
        #self.Tt2o=np.zeros(len(self.a))
        self.Tt1o=self.Tt*x
        self.Tt2o=self.Tt*y

        self.fric=self.Tt/(self.Tno-self.P*1e-6)
        self.state=np.log(np.sinh(self.Tt/(self.Tno-self.P*1e-6)/self.a)*2.0*self.V0/self.slipv)*self.a
        #self.state1=np.log(np.sinh(self.Tt1o/self.Tno/self.a)*2.0*self.V0/self.slipv1)*self.a
        #self.state2=np.log(np.sinh((self.Tt2o)/self.Tno/self.a)*2.0*self.V0/(self.slipv2))*self.a
        
        #print(self.state1,self.state2)
        T_globalarr=[]
        for i in range(len(self.rake)):
            T_local=np.zeros(3)
            T_local[0]=cos(self.rake[i])
            T_local[1]=sin(self.rake[i])
            Me=self.eleVec[i].reshape([3,3])
            T_global=np.dot(Me.transpose(),T_local)
            #print(self.Tt1o[i],self.Tt2o[i],T_global)
            T_globalarr.append(T_global)  
        self.T_globalarr=np.array(T_globalarr)



    def _stage_elastic_rates_local(self, u1, u2):
        blocks = getattr(self, '_rk_local_blocks', self.local_blocks)
        AdotV1, AdotV2, dsigmadt = self.tree_block.blocks_process_MVM(u1, u2, blocks)
        if self.fix_Tn:
            dsigmadt = np.zeros(len(u1), dtype=np.float64)
        return np.array([dsigmadt, AdotV1, AdotV2])

    def _extra_traction_rate(self):
        """Optional global [normal, shear1, shear2] rate in Pa/s; tension positive."""
        return None

    def _rk_comm(self):
        return self.diag_comm if self.Lt_jud else comm

    def _sum_allreduce_array(self, values):
        """Numeric array Allreduce without Python-object pickling."""
        send = np.ascontiguousarray(values, dtype=np.float64)
        receive = np.empty_like(send)
        self._rk_comm().Allreduce(send, receive, op=MPI.SUM)
        return receive

    def _accepted_normal_product(self, u1, u2):
        return self._stage_elastic_rates_local(u1, u2)[0]

    def _ltm_local_product(self, u1, u2, components):
        return np.asarray(self.tree_block.blocks_process_MVM(
            u1, u2, self.local_blocks, row_indices=self._ltm_block_rows,
            row_count=len(self.local_index), components=components))

    def _ltm_reduce_product(self, normal_only):
        started = MPI.Wtime()
        u1, u2 = self._ltm_packet[4:].reshape(2, -1)
        components = (2,) if normal_only else ((0, 1) if self.fix_Tn else (2, 0, 1))
        partial = self._ltm_local_product(u1, u2, components)
        after_mvm = MPI.Wtime()
        result = np.empty_like(partial) if self.row_comm.Get_rank() == 0 else None
        self.row_comm.Reduce(partial, result, op=MPI.SUM, root=0)
        self.mpi_mvm_compute_time += after_mvm - started
        self.compute_time += after_mvm - started
        self.mpi_rate_reduce_time += MPI.Wtime() - after_mvm
        self.mpi_mvm_calls += 1
        return result

    def _ltm_product(self, u1, u2, *, normal_only=False):
        # A single numeric message carries the operation and two source vectors.
        packet = self._ltm_packet
        packet[0] = 2 if normal_only else 1
        packet[4:].reshape(2, -1)[:] = u1, u2
        started = MPI.Wtime()
        self.row_comm.Bcast(packet, root=0)
        self.mpi_velocity_reduce_time += MPI.Wtime() - started
        return self._ltm_reduce_product(normal_only)

    def _update_stage_elastic_mpi(self, local_velocity):
        velocity = np.zeros((2, len(self.slipv)), dtype=np.float64)
        velocity[:, self.local_index] = local_velocity
        started = MPI.Wtime()
        velocity = self._sum_allreduce_array(velocity)
        after_velocity = MPI.Wtime()
        u1 = velocity[0] - self.slipvC * np.cos(self.rake0)
        u2 = velocity[1] - self.slipvC * np.sin(self.rake0)
        if hasattr(self, '_ltm_packet'):
            self.mpi_velocity_reduce_time += after_velocity - started
            rates = self._ltm_product(u1, u2)
            if self.fix_Tn:
                rates = np.vstack((np.zeros(len(self.local_index)), rates))
            field_indices = self.local_index
        else:
            local_rates = self._stage_elastic_rates_local(u1, u2)
            after_mvm = MPI.Wtime()
            rates = self._sum_allreduce_array(local_rates)
            self.mpi_velocity_reduce_time += after_velocity - started
            self.mpi_mvm_compute_time += after_mvm - after_velocity
            self.mpi_rate_reduce_time += MPI.Wtime() - after_mvm
            self.mpi_mvm_calls += 1
            field_indices = slice(None)
        extra = self._extra_traction_rate()
        if extra is not None:
            rates += extra[:, field_indices]  # Apply once, after matrix reduction.
        # Kernels/loading use tension-positive stress; RK Tno is compression-positive.
        self.dsigmadt = -(rates[0] + self.normal_loading[field_indices])
        self.AdotV1, self.AdotV2 = rates[1], rates[2]
        local = slice(None) if hasattr(self, '_ltm_packet') else self.local_index
        return self.dsigmadt[local], self.AdotV1[local], self.AdotV2[local]

    def _project_effective_normal_rate(self, Tno, normal_rate):
        """Apply a one-sided lower bound to effective normal stress.

        ``Tno`` is compression-positive and stored in MPa, while pore pressure
        and the supplied rates use Pa and Pa/s.  At the lower bound, only a rate
        that would further reduce effective compression is suppressed.  A rate
        that increases compression is left unchanged, so contact can recover
        naturally after reaching the bound.
        """
        idx = self.local_index
        floor_pa = 0.1e6
        pore_pressure = self.P[idx]
        pore_pressure_rate = self.dPdt0[idx]
        effective_normal = Tno * 1e6 - pore_pressure
        effective_rate = normal_rate - pore_pressure_rate
        unloading_at_floor = ((effective_normal <= floor_pa) &
                              (effective_rate < 0.0))

        # Keep effective stress fixed at the floor.  When pore pressure varies,
        # matching its rate is required; setting total normal rate to zero would
        # still let the effective stress cross the bound.
        projected_rate = np.where(
            unloading_at_floor, pore_pressure_rate, normal_rate)
        return np.maximum(effective_normal, floor_pa), projected_rate

    def update_ftc(self,slipv,state,ftc):
        # Select distinct healing parameters for slow and fast slip.

        Vsafe = np.maximum(slipv, np.finfo(np.float64).tiny,)
        # Target coseismic weakening
        Vw_local = self.ftc_Vw[self.local_index]
        delta_mu_w = (self.ftc_dmu_max * np.maximum(1.0 - Vw_local / Vsafe, 0.0))

        # Hard KQT switch
        high_velocity = (slipv >= self.ftc_Vtransition)

        k_eff = np.where(high_velocity, self.ftc_k_high, self.ftc_k_low)

        Q_eff = np.where(high_velocity, self.ftc_Q_high, self.ftc_Q_low)

        Tref_eff_C = np.where(high_velocity, self.ftc_Tref_high_C, self.ftc_Tref_low_C)

        # Convert both temperatures to Kelvin here
        Tref_eff_K = Tref_eff_C + 273.15
        Tcore_K = (self.Tempe[self.local_index] + 273.15)

        Tref_eff_K = np.maximum(Tref_eff_K, 1.0)
        Tcore_K = np.maximum(Tcore_K, 1.0)

        reaction_rate = (k_eff * np.exp((Q_eff / self.Rgas) * (1.0 / Tref_eff_K - 1.0 / Tcore_K)))

        # Equivalent to:
        # V/L*(Delta_mu_w-ftc)
        # - reaction_rate*(ftc-c)
        dftcdt = (slipv / self.ftc_L * (delta_mu_w - ftc) + reaction_rate * (self.ftc_target - ftc))

        # state = f0 + b*psi psi_eff = state - ftc
        psi_eff = state - ftc

        return dftcdt, psi_eff

    def _traction_velocity(self, Tno, traction, state, ftc):
        """Solve isotropic friction and radiation damping for the signed velocity vector."""
        idx = self.local_index
        a = self.a[idx]
        strength = a * np.maximum(Tno*1e6-self.P[idx], 0.1e6)
        damping = self.mu/(2.0*self.Cs)
        magnitude = np.hypot(*traction)
        target = magnitude*1e6
        psi = state-ftc if self.IfFTC else state
        log_scale = np.log(2.0*self.V0) + np.clip(-psi/a, -700, 700)
        scale = np.exp(log_scale)

        # In q = asinh(V/scale), the force balance is increasing and convex.
        # Friction alone and damping alone each give an upper bound on q.
        with np.errstate(divide='ignore'):
            damping_bound = np.logaddexp(0., np.log(2.0*target/damping)-log_scale)
        q = np.minimum(target/strength, damping_bound)
        for _ in range(48):
            speed = -0.5*np.exp(log_scale+q)*np.expm1(-2.0*q)
            residual = strength*q + damping*speed - target
            change = residual/(strength + damping*np.hypot(scale,speed))
            q = np.maximum(q-change, 0.)
            if np.all(np.abs(change)<=1e-13*np.maximum(q,1.)):
                break
        speed = -0.5*np.exp(log_scale+q)*np.expm1(-2.0*q)
        direction = np.divide(traction,magnitude,out=np.zeros_like(traction),where=magnitude>0.)
        return direction*speed

    def derivative_(self, values):
        Tno, _, _, state, ftc = values
        traction = values[1:3]  # Total shear traction before radiation damping, MPa.
        velocity = self._traction_velocity(Tno,traction,state,ftc)
        slipv = np.hypot(*velocity)
        normal_rate, shear1, shear2 = self._update_stage_elastic_mpi(velocity)
        idx = self.local_index
        b, dc, f0 = self.b[idx], self.dc[idx], self.f0[idx]
        normal_rate = self._project_effective_normal_rate(Tno, normal_rate)[1]
        dstatedt = b/dc*(self.V0*np.exp(np.clip((f0-state)/b,-700,700))-slipv)
        dftcdt = self.update_ftc(slipv,state,ftc)[0] if self.IfFTC else np.zeros_like(state)
        # The prescribed scalar loading keeps its direction from the start of the step.
        angle = self.rake[idx]
        shear1 = shear1 + self.shear_loading[idx]*np.cos(angle)
        shear2 = shear2 + self.shear_loading[idx]*np.sin(angle)
        rates = np.array([normal_rate*1e-6,shear1*1e-6,shear2*1e-6,dstatedt,dftcdt])
        return rates, velocity

    def _finish_scalar_step(self, h):
        # Commit only after acceptance. Rejected trials leave slip and rake untouched.
        idx = self.local_index
        increments = np.zeros((2, len(self.slipv)), dtype=np.float64)
        increments[:,idx] = self._rk_slip_increment
        ds1, ds2 = self._sum_allreduce_array(increments)
        u1 = ds1 - h*self.slipvC*np.cos(self.rake0)
        u2 = ds2 - h*self.slipvC*np.sin(self.rake0)
        if getattr(self, 'fix_Tn', False):
            delta_normal = np.zeros(len(idx))
        elif hasattr(self, '_ltm_packet'):
            delta_normal = self._ltm_product(u1, u2, normal_only=True)[0]
        else:
            started = MPI.Wtime()
            partial_normal = self._accepted_normal_product(u1, u2)
            after_mvm = MPI.Wtime()
            delta_normal = self._sum_allreduce_array(partial_normal)[idx]
            self.mpi_mvm_compute_time += after_mvm - started
            self.mpi_rate_reduce_time += MPI.Wtime() - after_mvm
            self.mpi_mvm_calls += 1
        extra = self._extra_traction_rate()
        if extra is not None:
            delta_normal += h*extra[0,idx]

        # Preserve the accepted-step effective normal stress projection.
        saved = getattr(self, '_rk_compensation', {})
        normal, normal_residual = self._rk_compensated_add(
            self.Tno_local, -(delta_normal+h*self.normal_loading[idx])*1e-6,
            saved.get('Tno', np.zeros_like(self.Tno_local)))
        normal_floor = (self.P[idx] + 0.1e6)*1e-6
        below_floor = normal < normal_floor
        normal = np.maximum(normal, normal_floor)
        normal_residual[below_floor] = 0.
        self._rk_compensation = self._rk_trial_compensation.copy()
        self._rk_compensation['Tno'] = normal_residual

        traction = self._rk_values[1:3]
        state, ftc = self._rk_values[3:5]
        local_velocity = self._traction_velocity(normal,traction,state,ftc)
        local_fields = np.zeros((3, len(self.slipv)), dtype=np.float64)
        local_fields[:2,idx] = local_velocity
        local_fields[2,idx] = np.where(np.hypot(*traction)>0.,
                                       np.arctan2(traction[1],traction[0]),self.rake[idx])
        self.slipv1, self.slipv2, self.rake = self._sum_allreduce_array(local_fields)
        self.slipv = np.hypot(self.slipv1,self.slipv2)
        self.slip1 += ds1
        self.slip2 += ds2
        self.slip = np.hypot(self.slip1,self.slip2)
        if self.IfFTC:
            ftc_values = np.zeros(len(self.slipv), dtype=np.float64)
            ftc_values[idx] = ftc
            self.ftc = self._sum_allreduce_array(ftc_values)
            self.ftc_local = self.ftc[idx].copy()

        t1, t2 = traction - (self.mu/(2.0*self.Cs))*local_velocity*1e-6
        return normal,t1,t2

    def Calc_Pmatrix(self):
        K=len(self.zp)
        z_k = self.zp
        c_hyd = self.Chyd 
        dz = np.diff(self.zp)
        #for j in range(len(self.eleVec)):
        for i in range(K-1):
            if(i==0):
                self.Pmatrix[0,0]=c_hyd*(np.exp(-(2*z_k[0]-dz[0]/2))+np.exp(-(2*z_k[0]+dz[0]/2)))/(dz[0]*dz[0])
                self.Pmatrix[0,1]=-c_hyd*(np.exp(-(2*z_k[0]-dz[0]/2))+np.exp(-(2*z_k[0]+dz[0]/2)))/(dz[0]*dz[0])
            else:
                self.Pmatrix[i,i]=c_hyd*(np.exp(-(2*z_k[i]-dz[i]/2))+np.exp(-(2*z_k[i]+dz[i]/2)))/(dz[i]*dz[i])
                self.Pmatrix[i,i+1]=-c_hyd*np.exp(-(2*z_k[i]+dz[i]/2))/(dz[i]*dz[i])
                self.Pmatrix[i,i-1]=-c_hyd*np.exp(-(2*z_k[i]-dz[i]/2))/(dz[i]*dz[i])

    def Calc_Tmatrix(self):
        K=len(self.zp)
        z_k = self.zp
        cth = self.cth 

        sourcep=self.regularized_2d_kernel(self.yp[:-1], epsilon=0.1)
        self.sourcep2=sourcep*sourcep


        dz = np.diff(self.zp)
        #for j in range(len(self.eleVec)):
        for i in range(K-1):
            if(i==0):
                self.Tmatrix[0,0]=cth*(np.exp(-(2*z_k[0]-dz[0]/2))+np.exp(-(2*z_k[0]+dz[0]/2)))/(dz[0]*dz[0])
                self.Tmatrix[0,1]=-cth*(np.exp(-(2*z_k[0]-dz[0]/2))+np.exp(-(2*z_k[0]+dz[0]/2)))/(dz[0]*dz[0])
            else:
                self.Tmatrix[i,i]=cth*(np.exp(-(2*z_k[i]-dz[i]/2))+np.exp(-(2*z_k[i]+dz[i]/2)))/(dz[i]*dz[i])
                self.Tmatrix[i,i+1]=-cth*np.exp(-(2*z_k[i]+dz[i]/2))/(dz[i]*dz[i])
                self.Tmatrix[i,i-1]=-cth*np.exp(-(2*z_k[i]-dz[i]/2))/(dz[i]*dz[i])
    
    

    def Calc_P_implicit_mpi(self,dt):
        e = self.DilatancyC  
        
        beta = self.EPermeability    
        c_hyd = self.Chyd
        dc=self.dc[self.local_index]
        f0=self.f0[self.local_index]
        b=self.b[self.local_index]
        slipv=self.slipv[self.local_index]
        h = self.hs[self.local_index]
        P=np.copy(self.P)
        dPdt0=np.copy(self.dPdt0)
        Parr=np.copy(self.Parr)
        z_k = self.zp

        dz = np.diff(self.zp)
        #delta=self.slip
        K=len(self.zp)
        M=self.Pmatrix[:-1,:-1]*dt+np.eye(K-1)
        lu, piv = lu_factor(M)
        #print('self.state_local',np.max(self.state_local))
        theta=dc/self.V0*np.exp((self.state_local-f0)/b)
        dthetadt=1.0-slipv*theta/dc
        #g=e*h*self.slipv/(2.0*beta*c_hyd*dc)*np.log(self.slipv*self.state/dc)*np.exp(-delta/dc)
        #dstatedt = self.b / dc * (self.V0 * np.exp((self.f0 - self.state) / self.b) - self.slipv)
        if(self.Ifcouple==True and self.Ifdila==True):
            g=-e*h/(2.0*beta*c_hyd*theta)*dthetadt
            
            self.porosity[self.local_index]=self.porosity[self.local_index]-e/theta*dthetadt*dt
        elif(self.Ifdila==True and self.Ifthermal==False):
            g=-e*h/(2.0*beta*c_hyd*theta)*dthetadt
            self.porosity[self.local_index]=self.porosity[self.local_index]-e/theta*dthetadt*dt
        else:
            g=dthetadt*0.0
        
        #print('gmax:',np.max(g[self.local_index]),'   gmin:',np.min(g[self.local_index]))
        
        for i in range(len(self.local_index)):
            k=self.local_index[i]
            bv=np.copy(Parr[k,:-1])
            bv[0]=bv[0]-2.0*c_hyd*np.exp(-(z_k[0]-dz[0]/2))*g[i]*dt/dz[0]
            #B1.append(b[0])
            bv[-1]=bv[-1]+dt/(dz[-1]*dz[-1])*c_hyd*np.exp(-(2.0*z_k[-2]+dz[-1]/2))*self.P0
            #couple with temperature
            
            if(self.Ifthermal==True):
               bv=bv+dt*self.At*self.dTdtmatrix[k,:-1]
            x = lu_solve((lu, piv), bv)
            Parr[k,:-1]=np.copy(x)
            #self.dPdt0[i]=(x[0]*1e-6-self.P[i])/dt
            term1 = -np.exp(-(z_k[0] - dz[0]/2)) * (Parr[k,0] - Parr[k,1]+2*dz[0]*g[i]*exp(z_k[0]))
            term2 = np.exp(-(z_k[0] + dz[0]/2)) * (Parr[k,1] - Parr[k,0])
            dPdt0[k]=c_hyd * np.exp(-z_k[0]) * (term1 + term2) / dz[0]**2+self.At*self.dTdtmatrix[k,0]
            #self.dPdt0[i]=0
            P[k]=Parr[k,0]
            
        #print('rank ',rank,np.max(P[self.local_index]),np.min(P[self.local_index]))
        return P,dPdt0,Parr

    

    def Calc_T_implicit_mpi(self,dt):
        
        trac=np.sqrt(self.Tt1o_local*self.Tt1o_local+self.Tt2o_local*self.Tt2o_local)
        slipv=self.slipv[self.local_index]
        Tempe=np.copy(self.Tempe)
        dTdt0=np.copy(self.dTdt0)
        Tarr=np.copy(self.Tempearr)
        z_k = self.zp

        dz = np.diff(self.zp)
        #delta=self.slip
        K=len(self.zp)
        M=self.Tmatrix[:-1,:-1]*dt+np.eye(K-1)
        lu, piv = lu_factor(M)
        #print('self.state_local',np.max(self.state_local))
        
        #g=e*h*self.slipv/(2.0*beta*c_hyd*dc)*np.log(self.slipv*self.state/dc)*np.exp(-delta/dc)
        #dstatedt = self.b / dc * (self.V0 * np.exp((self.f0 - self.state) / self.b) - self.slipv)
        #g=-trac*1e6*slipv/(2.0*self.c*self.density*self.cth)
        #g=-trac*1e6*slipv/(2.0*self.c*1000*self.cth)
        #g=slipv*0.0
        g=-trac*1e6*slipv/(2.0*self.c*self.cth)
        g=slipv*0.0
        #print('gmax:',np.max(g[self.local_index]),'   gmin:',np.min(g[self.local_index]))
        maxval=0
        maxtra=0
        halfwidth=self.hs*0.5
        for i in range(len(self.local_index)):
            k=self.local_index[i]
            bv=np.copy(Tarr[k,:-1])
            bv[0]=bv[0]-2.0*self.cth*np.exp(-(z_k[0]-dz[0]/2))*g[i]*dt/dz[0]
            #B1.append(b[0])
            bv[-1]=bv[-1]+dt/(dz[-1]*dz[-1])*self.cth*np.exp(-(2.0*z_k[-2]+dz[-1]/2))*self.T0
            
            Ind_term=trac[i]*1e6*slipv[i]/(self.c)*np.exp(-self.yp[:-1]*self.yp[:-1]/(2.0*halfwidth[k]*halfwidth[k]))/(sqrt(2.0*np.pi)*halfwidth[k])
            #Ind_term=self.sourcep2*trac[i]*1e6*slipv[i]/self.c
            bv=bv+Ind_term*dt
            if(Ind_term[0]>maxval):
                maxval=Ind_term[0]
                #maxtra=trac[i]*1e6*slipv[i]/(self.c)
            x = lu_solve((lu, piv), bv)
            Tarr[k,:-1]=np.copy(x)
            
            if(self.Ifdila==True):
                self.dTdtmatrix[k,:-1]=np.dot(-self.Tmatrix[:-1,:-1],x)
                self.dTdtmatrix[k,0]=self.dTdtmatrix[k,0]-2.0*self.cth*np.exp(-(z_k[0]-dz[0]/2))*g[i]/dz[0]
                self.dTdtmatrix[k,-2]=self.dTdtmatrix[k,-2]+1.0/(dz[-1]*dz[-1])*self.cth*np.exp(-(2.0*z_k[-2]+dz[-1]/2))*self.T0
                self.dTdtmatrix[k,:-1]=self.dTdtmatrix[k,:-1]+Ind_term
            #self.dPdt0[i]=(x[0]*1e-6-self.P[i])/dt
            term1 = -np.exp(-(z_k[0] - dz[0]/2)) * (Tarr[k,0] - Tarr[k,1]+2*dz[0]*g[i]*exp(z_k[0]))
            term2 = np.exp(-(z_k[0] + dz[0]/2)) * (Tarr[k,1] - Tarr[k,0])
            dTdt0[k]=self.cth * np.exp(-z_k[0]) * (term1 + term2) / dz[0]**2+Ind_term[0]
            #print(np.max(np.exp(-self.yp[:-1]*self.yp[:-1]/(2.0*self.halfwidth*self.halfwidth))))
            
            #self.dPdt0[i]=0
            Tempe[k]=Tarr[k,0]
            #print(Tempe[k])
        #print('maxval:',maxval,maxtra)
        #print('rank ',rank,np.max(P[self.local_index]),np.min(P[self.local_index]))
        return Tempe,dTdt0,Tarr
    

    def init_mpi_local_variables(self):
        self._rk_compensation = {}
        if(self.Lt_jud==False):
            self.Tno_local=self.Tno[self.local_index]
            self.Tt1o_local=self.Tt1o[self.local_index]
            self.Tt2o_local=self.Tt2o[self.local_index]
            self.state_local=self.state[self.local_index]
            self.ftc_local=self.ftc[self.local_index]
            self.counts = comm.gather(len(self.local_index), root=0)
            self.displs = comm.gather(self.local_index[0], root=0)
            self.index0=np.arange(0,len(self.eleVec),1)
            self.index_ = np.setdiff1d(self.index0, self.local_index)
        else:
            row, col = self.cart_comm.Get_coords(rank)
            if(col==0):
                self.Tno_local=self.Tno[self.local_index]
                self.Tt1o_local=self.Tt1o[self.local_index]
                #print(np.max(self.Tt1o_local),rank)
                self.Tt2o_local=self.Tt2o[self.local_index]
                self.state_local=self.state[self.local_index]
                self.ftc_local=self.ftc[self.local_index]
                output_rows = self.diag_comm.gather(self.local_index, root=0)
                if self.diag_comm.Get_rank() == 0:
                    self._ltm_output_order = np.concatenate(output_rows)
                    self._ltm_output_counts = [4*len(indices) for indices in output_rows]
                    self._ltm_output_displs = np.cumsum([0] + self._ltm_output_counts[:-1])
                self.index0=np.arange(0,len(self.eleVec),1)
                self.index_ = np.setdiff1d(self.index0, self.local_index)
            else:
                self.Tno_local=None
                self.Tt1o_local=None
                self.Tt2o_local=None
                self.state_local=None
                self.ftc_local=None
                self.index0=None
                self.index_ = None
            



    def simu_forward_mpi_LTM(self, dttry):
        """Advance using the matrix blocks distributed over each Cartesian row."""
        if not hasattr(self, '_ltm_packet'):
            self._ltm_packet = np.empty(4 + 2*len(self.slipv), dtype=np.float64)
            row_positions = np.empty(len(self.slipv), dtype=np.intp)
            row_positions[self.local_index] = np.arange(len(self.local_index))
            self._ltm_block_rows = [row_positions[block.row_cluster] for block in self.local_blocks]

        packet = self._ltm_packet
        if self.row_comm.Get_rank() == 0:
            h, dtnext = self._simu_forward_mpi(dttry)
            packet[:4] = 0, h, dtnext, self.time
            packet[4:].reshape(2, -1)[:] = self.slipv1, self.slipv2
            self.row_comm.Bcast(packet, root=0)
        else:
            while True:
                started = MPI.Wtime()
                self.row_comm.Bcast(packet, root=0)
                if packet[0] == 0:
                    break
                self.mpi_velocity_reduce_time += MPI.Wtime() - started
                self._ltm_reduce_product(normal_only=(packet[0] == 2))
            h, dtnext, self.time = packet[1:4]
            self.slipv1[:], self.slipv2[:] = packet[4:].reshape(2, -1)
        self.dtnext = dtnext
        return h, dtnext

    def simu_forward_mpi_(self, dttry):
        return self._simu_forward_mpi(dttry)

    def _simu_forward_mpi(self, dttry):
        """Shared adaptive step controller and accepted-state update."""
        rk_comm = self._rk_comm()
        h = dttry
        self.RelTol1, self.RelTol2 = 1e-4, RK_VELOCITY_RTOL
        tolerances = np.array([self.RelTol1, self.RelTol2])
        for rejected in range(21):
            started = MPI.Wtime()
            _, _, _, state = self.RungeKutte_solve_Dormand_Prince_(h)
            self.RK_time += MPI.Wtime() - started
            errors = np.array([self.Relerrormax1, self.Relerrormax2])
            errors[~np.isfinite(errors)] = np.inf
            global_errors = np.empty_like(errors)
            rk_comm.Allreduce(errors, global_errors, op=MPI.MAX)
            suggested = h*0.9*np.min((tolerances/global_errors)**0.2)
            if np.all(global_errors < tolerances):
                dtnext = min(1.5*h, suggested)
                break
            next_h = max(0.5*h, suggested)
            if next_h < 1e-15 or rejected == 20:
                if rk_comm.Get_rank() == 0:
                    print(f'RK step rejected at iteration {self.step}: dt={h:.17g} s, '
                          f'next dt={next_h:.17g} s, errors={global_errors}.', flush=True)
                comm.Abort(1)
                raise SystemExit(1)
            h = next_h

        self.Tno_local, self.Tt1o_local, self.Tt2o_local = self._finish_scalar_step(h)
        self.time += h
        self.state_local = state

        output_due = self.step % self.Para0['outsteps'] == 0
        if self.Ifthermal:
            self.Tempe, self.dTdt0, self.Tempearr = self.Calc_T_implicit_mpi(h)
            if output_due:
                for name in ('dTdt0', 'Tempe', 'Tempearr'):
                    values = getattr(self, name)
                    values[self.index_] = 0
                    setattr(self, name, rk_comm.allreduce(values, op=MPI.SUM))
        if self.Ifdila:
            self.P, self.dPdt0, self.Parr = self.Calc_P_implicit_mpi(h)
            if output_due:
                for name in ('dPdt0', 'P', 'Parr'):
                    values = getattr(self, name)
                    values[self.index_] = 0
                    setattr(self, name, rk_comm.allreduce(values, op=MPI.SUM))
        self._output_accepted_fault_step(rk_comm)
        return h, dtnext

    def _output_accepted_fault_step(self, rk_comm):
        for i, station_index in enumerate(self.fault_station_index):
            matches = np.flatnonzero(self.local_index == station_index)
            if matches.size:
                local = int(matches[0])
                with open(os.path.join(self.mpioutdirectory, self.faultstation_names[i]), 'a') as stream:
                    stream.write(f'{self.time:.6f} {self.slipv1[station_index]:.6e} '
                                 f'{self.slipv2[station_index]:.6e} {self.slipv[station_index]:.6e} '
                                 f'{self.Tt1o_local[local]:.6e} {self.Tt2o_local[local]:.6e} '
                                 f'{self.Tno_local[local]:.6e}\n')
        if self.step % self.Para0['outsteps'] != 0:
            return

        started = MPI.Wtime()
        root = rk_comm.Get_rank() == 0
        local_fields = (self.Tno_local, self.Tt1o_local, self.Tt2o_local, self.state_local)
        if self.Lt_jud:
            # Lattice rows are spatial partitions and may be discontiguous globally.
            packed = np.column_stack(local_fields)
            receive = None
            if root:
                gathered = np.empty((len(self.slipv), 4), dtype=np.float64)
                receive = (gathered, self._ltm_output_counts, self._ltm_output_displs, MPI.DOUBLE)
            rk_comm.Gatherv(packed, receive, root=0)
            if root:
                for field, values in zip((self.Tno, self.Tt1o, self.Tt2o, self.state), gathered.T):
                    field[self._ltm_output_order] = values
        else:
            for local, global_field in zip(local_fields, (self.Tno, self.Tt1o, self.Tt2o, self.state)):
                receive = (global_field, self.counts, self.displs, MPI.DOUBLE) if root else None
                rk_comm.Gatherv(local, receive, root=0)

        if self.Ifdila:
            self.porosity[self.index_] = 0
            recv = np.empty_like(self.porosity) if root else None
            rk_comm.Reduce(self.porosity, recv, op=MPI.SUM, root=0)
            if root:
                self.porosity = recv
        self.comm_time += MPI.Wtime() - started
        if root:
            self.Tt = np.sqrt(self.Tt1o*self.Tt1o + self.Tt2o*self.Tt2o)
            self.fric = self.Tt/(self.Tno-self.P*1e-6)

    # def calc_loading_rate(self):
    #     import greenfunctions_lib.dislocation_lib as dislocation_lib
    #     fvector=[1,0,0]
    #     nu=self.lambda_/(2.0*(self.lambda_+self.mu_))
    #     for i in range(len(self.xg)):
    #         P1=np.copy(self.nodelst[self.elelst[i,0]-1])
    #         P2=np.copy(self.nodelst[self.elelst[i,1]-1])
    #         P3=np.copy(self.nodelst[self.elelst[i,2]-1])

    #         source_p=np.array([P1,P2,P3])

    #         sigma_obs=dislocation_lib.compute_dislocation_stresses(self.xg[i].reshape([1,3]),np.array(source_p),fvector,nu,self.mu_,eps_ratio=0.05)
    #         stress=sigma_obs[:,0,:]
    #         stress=stress.transpose()
    #         stress=stress+stress0


    
      
    #RungeKutte iteration
    @staticmethod
    def _rk_compensated_add(old, increment, compensation):
        corrected = increment - compensation
        updated = old + corrected
        return updated, (updated - old) - corrected

    def RungeKutte_solve_Dormand_Prince_(self,h):
        if self.time+h==self.time:
            rk_comm=self._rk_comm()
            if rk_comm.Get_rank()==0:
                print(f'RK step rejected: time + dt == time at iteration {self.step} '
                      f'(time={self.time:.17g} s, dt={h:.17g} s, '
                      f'clock spacing={np.spacing(self.time):.17g} s).',flush=True)
            rk_comm.Barrier()
            comm.Abort(1)
            raise SystemExit(1)

        B21=.2
        B31=3./40
        B32=9./40.

        B41=44./45.
        B42=-56./15
        B43=32./9

        B51=19372./6561.
        B52=-25360/2187.
        B53=64448./6561.
        B54=-212./729.

        B61=9017./3168.
        B62=-355./33.
        B63=46732./5247.
        B64=49./176.
        B65=-5103./18656.

        B71=35./384.
        B73=500./1113.
        B74=125./192.
        B75=-2187./6784.
        B76=11./84.

        B81=5179./57600.
        B83=7571./16695.
        B84=393./640.
        B85=-92097./339200.
        B86=187./2100.
        B87=1./40.

        idx = self.local_index
        damping_mpa = self.mu/(2.0*self.Cs)*1e-6
        ftc = self.ftc_local if self.IfFTC else np.zeros_like(self.state_local)
        # Keep the elastic driving traction as the RK variable and apply damping
        # within the friction solve and when converting back to stored tractions.
        old_values = np.array([
            self.Tno_local,
            self.Tt1o_local+damping_mpa*self.slipv1[idx],
            self.Tt2o_local+damping_mpa*self.slipv2[idx],
            self.state_local,
            ftc,
        ])
        fields = ('Tno','traction1','traction2','state','ftc')
        saved = getattr(self, '_rk_compensation', {})
        compensation = np.zeros_like(old_values)
        for row,name in enumerate(fields):
            if name in saved and saved[name].shape == old_values[row].shape:
                compensation[row] = saved[name]

        def stage_update(increment):
            return self._rk_compensated_add(old_values,h*increment,compensation)

        # The Dormand-Prince coefficients also quadrature the two slip components.
        k1, v1 = self.derivative_(old_values)
        k2, _ = self.derivative_(stage_update(B21*k1)[0])
        k3, v3 = self.derivative_(stage_update(B31*k1+B32*k2)[0])
        k4, v4 = self.derivative_(stage_update(B41*k1+B42*k2+B43*k3)[0])
        k5, v5 = self.derivative_(stage_update(B51*k1+B52*k2+B53*k3+B54*k4)[0])
        k6, v6 = self.derivative_(stage_update(B61*k1+B62*k2+B63*k3+B64*k4+B65*k5)[0])
        fifth, residuals = stage_update(B71*k1+B73*k3+B74*k4+B75*k5+B76*k6)
        k7, velocity_fifth = self.derivative_(fifth)
        fourth = stage_update(B81*k1+B83*k3+B84*k4+B85*k5+B86*k6+B87*k7)[0]
        velocity_fourth = self._traction_velocity(fourth[0],fourth[1:3],fourth[3],fourth[4])

        self.Relerrormax1 = np.max(np.abs((fourth[3]-fifth[3])/fourth[3]))+1e-10
        velocity_scale = RK_VELOCITY_ATOL+RK_VELOCITY_RTOL*np.maximum(
            self.slipv[idx],np.hypot(*velocity_fifth))
        velocity_error = np.max(np.hypot(*(velocity_fourth-velocity_fifth))/velocity_scale)
        # Controllers divide by RelTol2; keep this error on the relative-tolerance scale.
        self.Relerrormax2 = max(RK_VELOCITY_RTOL*velocity_error,1e-10)
        if not np.isfinite(velocity_error) or not np.isfinite(fifth[:3]).all():
            self.Relerrormax2 = np.inf
        if self.IfFTC:
            ftc_scale = self.ftc_atol+self.ftc_rtol*np.maximum(np.abs(fifth[4]),np.abs(fourth[4]))
            ftc_error = np.max(np.abs(fourth[4]-fifth[4])/ftc_scale)
            self.Relerrormax1 = max(self.Relerrormax1,1e-4*ftc_error)
            if not np.isfinite(ftc_error) or np.any(fifth[4]<0.):
                self.Relerrormax1 = np.inf

        self._rk_trial_compensation = dict(zip(fields,residuals))
        self._rk_values = fifth
        self._rk_slip_increment = h*(B71*v1+B73*v3+B74*v4+B75*v5+B76*v6)
        # The controller commits the shear and normal tractions after acceptance.
        return fifth[0],self.Tt1o_local.copy(),self.Tt2o_local.copy(),fifth[3]

    #def ouputVTK(self,**kwargs):
    def writeVTK(self,fname):
        Nnode=self.nodelst.shape[0]
        Nele=self.elelst.shape[0]
        f=open(fname,'w')
        f.write('# vtk DataFile Version 3.0\n')
        f.write('test\n')
        f.write('ASCII\n')
        f.write('DATASET  UNSTRUCTURED_GRID\n')
        f.write('POINTS '+str(Nnode)+' float\n')
        for i in range(Nnode):
            f.write('%f %f %f\n'%(self.nodelst[i][0],self.nodelst[i][1],self.nodelst[i][2]))
        f.write('CELLS '+str(Nele)+' '+str(Nele*4)+'\n')
        for i in range(Nele):
            f.write('3 %d %d %d\n'%(self.elelst[i][0]-1,self.elelst[i][1]-1,self.elelst[i][2]-1))
        f.write('CELL_TYPES '+str(Nele)+'\n')
        for i in range(Nele):
            f.write('5 ')
        f.write('\n')
        

        f.write('CELL_DATA %d ' %(Nele))
        f.write('SCALARS Normal_[MPa] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.Tno)):
            f.write('%f '%(self.Tno[i]))
        f.write('\n')
        f.write('SCALARS Pore_pressure[MPa] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.P)):
            f.write('%f '%(self.P[i]*1e-6))
        f.write('\n')


        f.write('SCALARS Shear_[MPa] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.Tt)):
            f.write('%f '%(self.Tt[i]))
        f.write('\n')

        f.write('SCALARS Shear_1[MPa] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.Tt)):
            f.write('%f '%(self.Tt1o[i]))
        f.write('\n')

        f.write('SCALARS Shear_2[MPa] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.Tt)):
            f.write('%f '%(self.Tt2o[i]))
        f.write('\n')

        f.write('SCALARS rake[Degree] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.rake)):
            f.write('%f '%(self.rake[i]*180./np.pi))
        f.write('\n')


        f.write('SCALARS state float\nLOOKUP_TABLE default\n')
        for i in range(len(self.state)):
            f.write('%f '%(self.state[i]))
        f.write('\n')


        f.write('SCALARS Slipv[m/s] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.slipv)):
            f.write('%.40f '%(self.slipv[i]))
        f.write('\n')

        f.write('SCALARS Slipv1[m/s] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.slipv)):
            f.write('%.40f '%(self.slipv1[i]))
        f.write('\n')

        f.write('SCALARS Slipv2[m/s] float\nLOOKUP_TABLE default\n')
        for i in range(len(self.slipv)):
            f.write('%.40f '%(self.slipv2[i]))
        f.write('\n')

        f.write('SCALARS a float\nLOOKUP_TABLE default\n')
        for i in range(len(self.a)):
            f.write('%f '%(self.a[i]))
        f.write('\n')

        f.write('SCALARS b float\nLOOKUP_TABLE default\n')
        for i in range(len(self.b)):
            f.write('%f '%(self.b[i]))
        f.write('\n')

        f.write('SCALARS a-b float\nLOOKUP_TABLE default\n')
        for i in range(len(self.b)):
            f.write('%f '%(self.a[i]-self.b[i]))
        f.write('\n')

        f.write('SCALARS dc float\nLOOKUP_TABLE default\n')
        for i in range(len(self.dc)):
            f.write('%.10f '%(self.dc[i]))
        f.write('\n')

        f.write('SCALARS fric float\nLOOKUP_TABLE default\n')
        for i in range(len(self.fric)):
            f.write('%f '%(self.fric[i]))
        f.write('\n')


        f.write('SCALARS slip float\nLOOKUP_TABLE default\n')
        for i in range(len(self.slip)):
            f.write('%.20f '%(self.slip[i]))
        f.write('\n')

        f.write('SCALARS slip1 float\nLOOKUP_TABLE default\n')
        for i in range(len(self.slip)):
            f.write('%.20f '%(self.slip1[i]))
        f.write('\n')

        f.write('SCALARS slip2 float\nLOOKUP_TABLE default\n')
        for i in range(len(self.slip)):
            f.write('%.20f '%(self.slip2[i]))
        f.write('\n')

        f.write('SCALARS slip_plate float\nLOOKUP_TABLE default\n')
        for i in range(len(self.slipvC)):
            f.write('%.15f '%(self.slipvC[i]))
        f.write('\n')
        f.close()

    

    def writeVTU(self, fname,init=False):
        if not fname.endswith(".vtu"):
            fname += ".vtu"

        # 1. Create an unstructured mesh
        ugrid = vtk.vtkUnstructuredGrid()

        # 2. Point
        points = vtk.vtkPoints()
        for i in range(self.nodelst.shape[0]):
            points.InsertNextPoint(float(self.nodelst[i][0]),
                                float(self.nodelst[i][1]),
                                float(self.nodelst[i][2]))
        ugrid.SetPoints(points)

        # 3. Element (triangle)
        for i in range(self.elelst.shape[0]):
            tri = vtk.vtkTriangle()
            tri.GetPointIds().SetId(0, int(self.elelst[i][0]-1))
            tri.GetPointIds().SetId(1, int(self.elelst[i][1]-1))
            tri.GetPointIds().SetId(2, int(self.elelst[i][2]-1))
            ugrid.InsertNextCell(tri.GetCellType(), tri.GetPointIds())

        # 4. Write CellData
        def add_scalar(name, arr):
            data = vtk.vtkFloatArray()
            data.SetName(name)
            for v in arr:
                data.InsertNextValue(float(v))
            ugrid.GetCellData().AddArray(data)

        add_scalar("Normal_[MPa]", self.Tno)
        
        add_scalar("Shear_[MPa]", self.Tt)
        add_scalar("Shear_1[MPa]", self.Tt1o)
        add_scalar("Shear_2[MPa]", self.Tt2o)
        add_scalar("rake[Degree]", self.rake*180./np.pi)
        add_scalar("state", self.state)
        if self.IfFTC:
            add_scalar("FTC", self.ftc)
            add_scalar("state_effective", self.state-self.ftc)
            add_scalar("FTC_KQT_high_branch", (self.slipv >= self.ftc_Vtransition).astype(np.float64))
        add_scalar("Slipv[m/s]", self.slipv)
        add_scalar("Slipv1[m/s]", self.slipv1)
        add_scalar("Slipv2[m/s]", self.slipv2)
        add_scalar("fric", self.fric)
        add_scalar("slip[m]", self.slip)
        add_scalar("slip1[m]", self.slip1)
        add_scalar("slip2[m]", self.slip2)
        if(self.Ifdila==True):
            add_scalar("Pore_pressure[MPa]", self.P*1e-6)
            add_scalar("Porosity[Degree]", self.porosity)
        if(self.Ifthermal==True):
            add_scalar("Temperature[Degree]", self.Tempe)
        if(init==True):
            add_scalar("a", self.a)
            add_scalar("b", self.b)
            add_scalar("a-b", self.a - self.b)
            add_scalar("dc", self.dc)
            if self.IfFTC:
                add_scalar("FTC_Vw[m/s]", self.ftc_Vw)
            if(self.Ifdila==True or self.Ifthermal==True):
                add_scalar("shear zone width[m]", self.hs)
            add_scalar("slip_plate[m/s]", self.slipvC)
            if(self.InputRFZ==True):
                print(self.regeps)
                add_scalar("Regularized_fault_zone", self.regeps)
        # 5. Write file (binary + zlib compression)
        writer = vtk.vtkXMLUnstructuredGridWriter()
        writer.SetFileName(fname)
        writer.SetInputData(ugrid)
        writer.SetDataModeToBinary()      # Binary
        writer.SetCompressorTypeToZLib()  # Compression
        writer.Write()

    def readstation(self):
        station_file = self.dirname + "/station.txt"
        fault_station_file = self.dirname + "/faultstation.txt"


        def load_file_if_exists(filename):
            """Load a text file if it exists."""
            if os.path.exists(filename):
                try:
                
                    faultstation_names=[]
                    faultstation_data=[]
                    f=open(fault_station_file,'r')
                    for line in f:
                        tem=line.split()
                        #print(tem)
                        faultstation_names.append(tem[0])
                        faultstation_data.append([float(tem[1]),float(tem[2]),float(tem[3])])
                    f.close()
                    faultstation_data=np.array(faultstation_data)

                    print(f"Successfully loaded: {filename}")
                    
                    return faultstation_names,faultstation_data

                except ValueError as error:
                    print(f"Cannot read {filename} using np.loadtxt(): {error}")
                    return None
            else:
                print(f"File does not exist: {filename}")
                return None


        # self.station_data = load_file_if_exists(station_file)
        try:
            self.faultstation_names,self.faultstation_data = load_file_if_exists(fault_station_file)
            # print('!!!!!!!!!!!!!',self.faultstation_names,self.faultstation_data,len(self.faultstation_data))
        
        

        
        

            for i in range(len(self.faultstation_data)):
                # print('!!!!!!!!!!!',i,index1_source,self.mpioutdirectory+'/'+self.faultstation_names[i])
                dis=self.xg-self.faultstation_data[i]
                dis=np.linalg.norm(dis,axis=1)
                index1_source = np.argmin(dis)
                self.fault_station_index.append(index1_source)
                file = open(self.mpioutdirectory+'/'+self.faultstation_names[i], "w")
                
                
                
        except:
            print("reading fault station data: failed, please check the file format and content.")


        


    def get_value(self,x,y,z):
        Radius=np.linalg.norm(self.xg-np.array([x,y,z]),axis=1)
        index1_source = np.argsort(Radius)[0]
        return index1_source



    def outputtxt(self,fname):
        directory='out_txt'
        if not os.path.exists(directory):
            os.mkdir(directory)

        xmin,xmax=np.min(self.xg[:,0]),np.max(self.xg[:,0])
        zmin,zmax=np.min(self.xg[:,2]),np.max(self.xg[:,2])
        X1=np.linspace(xmin+self.maxsize,xmax-self.maxsize,500)
        Y1=np.linspace(zmin+self.maxsize,zmax-self.maxsize,300)
        #for i in range(self.xg):
        X_grid, Y_grid = np.meshgrid(X1, Y1)
        X=X_grid.flatten()
        Y=Y_grid.flatten()
        mesh1 = np.column_stack((X, Y))
        #print(self.xg[[0,2]].shape, self.slipv.shape)
        slipv_mesh=griddata(self.xg[:,[0,2]], self.slipv, mesh1, method='cubic')
        slipv_mesh=slipv_mesh.reshape((Y1.shape[0],X1.shape[0]))
        #plt.pcolor(slipv_mesh)
        #plt.show()
        f=open(directory+'/X_grid.txt','w')
        for i in range(slipv_mesh.shape[0]):
            for j in range(slipv_mesh.shape[1]):
                f.write('%f '%X_grid[i][j])
            f.write('\n')
        f.close()

        f=open(directory+'/Y_grid.txt','w')
        for i in range(slipv_mesh.shape[0]):
            for j in range(slipv_mesh.shape[1]):
                f.write('%f '%Y_grid[i][j])
            f.write('\n')
        f.close()


        f=open(directory+'/'+fname+'slipv'+'.txt','w')
        for i in range(slipv_mesh.shape[0]):
            for j in range(slipv_mesh.shape[1]):
                f.write('%.5f '%slipv_mesh[i][j])
            f.write('\n')
        f.close()


        slipv_mesh=griddata(self.xg[:,[0,2]], self.slipv1, mesh1, method='cubic')
        slipv_mesh=slipv_mesh.reshape((Y1.shape[0],X1.shape[0]))
        f=open(directory+'/'+fname+'slipv1'+'.txt','w')
        for i in range(slipv_mesh.shape[0]):
            for j in range(slipv_mesh.shape[1]):
                f.write('%.5f '%slipv_mesh[i][j])
            f.write('\n')
        f.close()

        slipv_mesh=griddata(self.xg[:,[0,2]], self.slipv2, mesh1, method='cubic')
        slipv_mesh=slipv_mesh.reshape((Y1.shape[0],X1.shape[0]))
        f=open(directory+'/'+fname+'slipv2'+'.txt','w')
        for i in range(slipv_mesh.shape[0]):
            for j in range(slipv_mesh.shape[1]):
                f.write('%.5f '%slipv_mesh[i][j])
            f.write('\n')
        f.close()

        slipv_mesh=griddata(self.xg[:,[0,2]], self.Tt, mesh1, method='cubic')
        slipv_mesh=slipv_mesh.reshape((Y1.shape[0],X1.shape[0]))
        f=open(directory+'/'+fname+'Traction'+'.txt','w')
        for i in range(slipv_mesh.shape[0]):
            for j in range(slipv_mesh.shape[1]):
                f.write('%.5f '%slipv_mesh[i][j])
            f.write('\n')
        f.close()

        # plt.pcolor(slipv_mesh)
        # plt.show()
